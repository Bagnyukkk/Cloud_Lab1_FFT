from __future__ import print_function, division
from Pyro4 import expose
import Pyro4
import math
import cmath
import time

try:
    xrange
except NameError:
    xrange = range

class Solver(object):
    def __init__(self, workers=None, input_file_name=None, output_file_name=None):
        self.input_file_name = input_file_name
        self.output_file_name = output_file_name
        self.workers = workers or []
        print("Solver initialized")
        print("Workers: {}".format(len(self.workers)))

    def solve(self):
        try:
            print("Job started - Parallel FFT")
            
            data = self.read_input()
            n = len(data)
            
            # Ensure N is a power of 2 for the simple Cooley-Tukey implementation
            log_n = math.log(n, 2)
            if not log_n.is_integer():
                print("Warning: Input size is not a power of 2. Zero-padding...")
                next_pow2 = 2 ** int(log_n + 1)
                data.extend([0] * (next_pow2 - n))
                n = next_pow2

            print("Processing FFT for N = {}".format(n))

            # Calculate matrix dimensions R * C = N
            log_r = int(math.log(n, 2) // 2)
            r_dim = 2 ** log_r
            c_dim = n // r_dim
            
            print("Decomposition: {} rows x {} columns".format(r_dim, c_dim))

            # Reshape 1D data to 2D Matrix (Row-major)
            matrix = [data[i * c_dim : (i + 1) * c_dim] for i in xrange(r_dim)]

            # FFT on Rows
            print("Stage 1: Computing FFT on rows...")
            matrix_stage1 = self.distributed_fft_rows(matrix)

            # Twiddle Multiplication & Transpose
            print("Intermediate: Applying Twiddle factors and Transposing...")
            transposed_matrix = [[0j] * r_dim for _ in xrange(c_dim)]
            
            # Constant for twiddle calculation
            coef = -2j * math.pi / n

            for r in xrange(r_dim):
                for c in xrange(c_dim):
                    # Apply Twiddle Factor: W_N ^ (r * c)
                    # val = val * exp(-2pi*i * r * c / N)
                    twiddle = cmath.exp(coef * r * c)
                    val = matrix_stage1[r][c] * twiddle
                    
                    # transpose
                    transposed_matrix[c][r] = val

            # FFT on Rows (Columns of original)
            print("Stage 2: Computing FFT on columns (transposed rows)...")
            matrix_stage2 = self.distributed_fft_rows(transposed_matrix)

            print("Finalizing results...")
            final_matrix = [[0j] * c_dim for _ in xrange(r_dim)]
            
            # Transpose back to get original order
            for r in xrange(c_dim):
                for c in xrange(r_dim):
                    final_matrix[c][r] = matrix_stage2[r][c]
            
            # Flatten
            result = []
            for row in final_matrix:
                result.extend(row)

            self.write_output(result)
            print("Job completed successfully!")

        except Exception as e:
            print("Error during execution:")
            print(e)
            raise

    def distributed_fft_rows(self, matrix):
        # Splits the matrix rows among workers and computes FFT on each row.
        num_rows = len(matrix)
        num_workers = len(self.workers)
        
        if num_workers == 0:
            # Sequential fallback
            return Solver.compute_fft_chunk(matrix)

        # Total rows assigned to each worker
        rows_per_worker = int(math.ceil(num_rows / num_workers))
        
        # Define a safe batch size (50 rows per message)
        BATCH_SIZE = 50 
        
        mapped = []

        # Distribute work
        for i in xrange(num_workers):
            # Calculate the total range of rows this worker is responsible for
            start_idx = i * rows_per_worker
            end_idx = min((i + 1) * rows_per_worker, num_rows)
            
            if start_idx < num_rows:
                # Instead of sending one huge chunk, we loop and send small batches
                worker_slice = matrix[start_idx:end_idx]
                
                for b in xrange(0, len(worker_slice), BATCH_SIZE):
                    batch = worker_slice[b : b + BATCH_SIZE]
                    # Assign this small batch to worker[i]
                    mapped.append(self.workers[i].compute_fft_chunk(batch))

        # Reduce (collect results)
        result_matrix = []
        print("Collecting results from {} batches...".format(len(mapped)))
        
        for future in mapped:
            # .value blocks until the specific batch returns
            result_matrix.extend(future.value)
            
        return result_matrix

    def read_input(self):
        #Reads numbers from input file. Assumes space or line separated
        data = []
        with open(self.input_file_name, "r") as f:
            raw_text = f.read().split()
            for x in raw_text:
                # Support float or simple int inputs
                data.append(complex(float(x), 0))
        return data

    def write_output(self, data):
        #Writes complex results to output file
        with open(self.output_file_name, "w") as f:
            # Write header
            f.write(str(len(data)) + "\n")
            for val in data:
                f.write("{:.6f} {:.6f}\n".format(val.real, val.imag))
        print("Output written to {}".format(self.output_file_name))

    @staticmethod
    @expose
    def compute_fft_chunk(rows):
        """
        Worker method: Receives a list of rows (lists of complex numbers)
        and returns a list of transformed rows.
        """
        result_rows = []
        for row in rows:
            result_rows.append(Solver._fft_recursive(row))
        return result_rows

    @staticmethod
    def _fft_recursive(x):
        """
        Standard 1D Cooley-Tukey FFT (Recursive).
        Expects length of x to be a power of 2.
        """
        N = len(x)
        if N <= 1:
            return x
        
        even = Solver._fft_recursive(x[0::2])
        odd = Solver._fft_recursive(x[1::2])
        
        T = [0j] * (N // 2)
        coef = -2j * math.pi / N
        
        for k in xrange(N // 2):
            T[k] = cmath.exp(coef * k) * odd[k]
            
        res = [0j] * N
        for k in xrange(N // 2):
            res[k] = even[k] + T[k]
            res[k + N // 2] = even[k] - T[k]
            
        return res