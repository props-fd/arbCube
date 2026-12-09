"""Next-action predictors on the observed board and the most recent ten held-view actions."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch import nn

WIDTH = 10
ACTIONS = 27
PAD = 27


def prepare(history, n):
    h = np.asarray(history)
    if h.ndim != 2 or len(h) != n:
        raise ValueError('History must be a batch in chronological order.')
    if h.size and (h.min() < 0 or h.max() > PAD):
        raise ValueError('Actions must be 0-26 or padding 27.')
    h = h[:, -WIDTH:].astype(np.int64, copy=False)
    return np.pad(h, ((0, 0), (WIDTH - h.shape[1], 0)), constant_values=PAD)


def suffix_keys(h):
    key = np.zeros(len(h), dtype=np.int64)
    for offset in range(1, WIDTH+1):
        key += (28 ** (offset-1)) * h[:, -offset]
        yield key.copy()


class MoveCounts:
    """Suffix counts backed off to shorter histories using a Dirichlet prior."""
    def fit(self, history, labels):
        self.unigram = np.bincount(labels,minlength=ACTIONS).astype(float) + 1
        self.unigram /= self.unigram.sum()
        self.tables = []
        for key in suffix_keys(history):
            keys, idx = np.unique(key, return_inverse=True)
            counts = np.bincount(idx*ACTIONS+labels, minlength=len(keys)*ACTIONS)
            self.tables.append((keys, counts.reshape(-1,ACTIONS).astype(np.int32)))
        return self

    def predict(self, history, strength=6):
        p = np.tile(self.unigram,(len(history),1)).astype(np.float32)
        short = None
        for level, (key,(keys,counts)) in enumerate(zip(suffix_keys(history),self.tables),1):
            ix = np.searchsorted(keys,key).clip(max=len(keys)-1)
            hit = keys[ix] == key
            if hit.any():
                c = counts[ix[hit]]
                p[hit] = (c + strength*p[hit]) / (c.sum(axis=1,keepdims=True)+strength)
            if level == 2:
                short = p.copy()
        return np.log(p),np.log(short)

    def save(self,path):
        arrays = {'unigram': self.unigram}
        for i,(keys,counts) in enumerate(self.tables):
            arrays[f'keys{i}'] = keys
            arrays[f'counts{i}'] = counts
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls,path):
        obj = cls()
        with np.load(path) as data:
            obj.unigram = data['unigram']
            obj.tables = [(data[f'keys{i}'],data[f'counts{i}']) for i in range(WIDTH)]
        return obj


class TemporalModel(nn.Module):
    """Shared history encoder with unconditional and stage-conditional move heads."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(28,24)
        self.encoder = nn.Sequential(nn.Flatten(),nn.Linear(WIDTH*24,192),nn.LayerNorm(192),
                                     nn.SiLU(),nn.Dropout(.15),nn.Linear(192,128),nn.LayerNorm(128),
                                     nn.SiLU(),nn.Dropout(.15))
        self.general = nn.Linear(128,27)
        self.conditional = nn.Linear(128,7*27)

    def forward(self,history):
        z = self.encoder(self.embed(history))
        general = self.general(z)
        conditional = self.conditional(z).view(-1,7,27) + general[:,None,:]
        return general, conditional


def component_scores(base,stage,history_net,ngrams):
    # Subtract the shared short-history prior before combining dependent predictors.
    long,short = ngrams
    general,conditional = history_net
    cond = torch.logsumexp(conditional + stage[:,:,None],1)
    return torch.stack((base, long-short, general-short, cond-general), dim=2)


def normalized(scores):
    return scores.log_softmax(1)


class ContextPolicy:
    """Use physical, rewired, tree_context, tree_counts, original, tree, ngram, or temporal."""
    def __init__(self,root,output,arm='physical'):
        self.arm = arm
        self.tree = self.graph = None
        root,output = Path(root).resolve(),Path(output)
        sys.path.insert(0,str(root/'model'))
        ck = root/'model/checkpoints'
        if arm not in {'physical','rewired','original','original_rewired','ngram','temporal','tree','tree_context','tree_counts'}:
            raise ValueError(f'Unknown arm {arm}')
        if arm in {'tree','tree_context','tree_counts'}:
            from boosted_policy import BoostedPolicy
            self.tree = BoostedPolicy(ck,sys.executable,'cubie')
        elif arm not in {'ngram','temporal'}:
            from history_policy import open_history_policy
            name = 'cubie_rewired' if arm in {'rewired','original_rewired'} else 'cubie_graph'
            self.graph = open_history_policy(ck/(name+'_ensemble.pt'))
        if arm not in {'original','original_rewired','tree'}:
            params = json.loads((output/'settings.json').read_text())
            self.strength = params['ngram_strength']
            self.counts = MoveCounts.load(output/'counts.npz')
            if arm not in {'ngram'}:
                self.net = TemporalModel()
                self.net.load_state_dict(torch.load(output/'temporal.pt',map_location='cpu',weights_only=True))
                self.net.eval()
            if arm in params['weights']:
                self.weights = torch.tensor(params['weights'][arm],dtype=torch.float32)

    def base(self,states,h):
        if self.tree is not None:
            m,s,_ = self.tree.predict(states,h[:,-2:])
            return torch.tensor(m),torch.tensor(s)
        m,s,_ = self.graph(torch.as_tensor(states),torch.as_tensor(h[:,-2:]))
        return m.log_softmax(1),s.log_softmax(1)

    @torch.inference_mode()
    def predict(self,states,history):
        states = np.asarray(states)
        h = prepare(history,len(states))
        if states.shape != (len(h),54):
            raise ValueError('Expected N by 54 boards.')
        out = []
        for start in range(0,len(h),512):
            b = h[start:start+512]
            if self.arm not in {'ngram','temporal'}:
                m,s = self.base(states[start:start+len(b)],b)
            if self.arm in {'original','original_rewired','tree'}:
                p = m
            else:
                long,short = map(torch.as_tensor,self.counts.predict(b,self.strength))
                if self.arm == 'ngram':
                    p = long
                else:
                    gen,cond = self.net(torch.as_tensor(b))
                    gen,cond = gen.log_softmax(1),cond.log_softmax(2)
                    if self.arm == 'temporal':
                        p = gen
                    else:
                        x = component_scores(m,s,(gen,cond),(long,short))
                        p = normalized(x @ self.weights)
            out.append(p.numpy())
        return np.concatenate(out) if out else np.empty((0,27),dtype=np.float32)

    def close(self):
        if self.tree:
            self.tree.close()
