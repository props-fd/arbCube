// Enumerate shared, legal search-tree neighborhoods using the experiment's
// exact four-piece tables.
#include "../cross_transfer/engine.cpp"
#include <cmath>

constexpr int bins = 9 * 16 * 16;
static int bin_and_stats(const int *state, float &average) {
  int ds[15], top = 0, total = 0;
  for (int k = 0; k < 15; ++k) {
    ds[k] = distances[k][pattern_key(state, groups[k])];
    top = std::max(top, ds[k]);
    total += ds[k];
  }
  int a = 0, b = 0;
  for (int d : ds) {
    a += d == top;
    b += d == top - 1;
  }
  average = float(total) / 15;
  return (top * 16 + a) * 16 + b;
}
extern "C" void leaf_bins(const int *states, int n, int *keys) {
  for (int j = 0; j < n; ++j) {
    float avg;
    keys[j] = bin_and_stats(states + 6 * j, avg);
  }
}
static void describe(const int *s, const float *values, float *z) {
  float avg;
  const int key = bin_and_stats(s, avg);
  z[0] = key / 256;
  z[1] = avg;
  z[2] = (key / 16) % 16 / 15.0f;
  z[3] = key % 16 / 15.0f;
  z[4] = values[key];
}
extern "C" void tree(const int *states, int n, const float *value, int depth,
                     float *out) {
  for (int i = 0; i < n; i++) {
    const int *st = states + 6 * i;
    for (int a = 0; a < 18; a++) {
      int s1[6];
      apply_move(st, a, s1);
      float root[5];
      describe(s1, value, root);
      for (int b = 0; b < 18; b++) {
        if (a / 3 == b / 3)
          continue;
        int s2[6];
        apply_move(s1, b, s2);
        std::copy(root, root + 5, out);
        describe(s2, value, out + 5);
        if (depth == 3) {
          float best[15], classic[15], means[15];
          int k = 0;
          for (int c = 0; c < 18; c++) {
            if (c / 3 == b / 3)
              continue;
            int s3[6];
            apply_move(s2, c, s3);
            float avg;
            int bin = bin_and_stats(s3, avg);
            best[k] = value[bin];
            classic[k] = bin / 256;
            means[k] = avg;
            k++;
          }
          std::sort(best, best + 15);
          std::sort(classic, classic + 15);
          std::sort(means, means + 15);
          out[10] = best[0];
          out[11] = best[1];
          out[12] = best[3];
          out[13] = best[7];
          out[14] = classic[0];
          out[15] = classic[1];
          out[16] = classic[3];
          out[17] = means[0];
        }
        out += depth == 3 ? 18 : 10;
      }
    }
  }
}
