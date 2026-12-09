import java.io.BufferedReader;
import java.io.InputStreamReader;

/** One line per request. Only the current sticker state is supplied to the solver. */
public class Solver {
    public static void main(String[] args) throws Exception {
        BufferedReader input = new BufferedReader(new InputStreamReader(System.in));
        for (String line; (line = input.readLine()) != null;) {
            String moves = MagicCubeNdSolve.solve(line.trim());
            if (!MagicCubeNdSolve.isSolved(MagicCubeNdSolve.apply(moves, line.trim()))) {
                throw new IllegalStateException("Java replay failed");
            }
            System.out.println(moves.trim());
        }
    }
}
