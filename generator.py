import random
import sys

def generate_file():    
    while True:
        try:
            user_input = input("Enter the Matrix Side Length (e.g., 1024, 2048, 4096): ")
            side_length = int(user_input)
            if side_length <= 0:
                print("Please enter a positive integer.")
                continue
            break
        except ValueError:
            print("Invalid input. Please enter a number.")

    # Calculate Total N (Matrix Side * Matrix Side)
    n = side_length * side_length
    filename = "fft_input.txt"

    # Calculate file size in MB
    est_size_mb = (n * 9) / (1024 * 1024)

    print(f"\nConfiguration:")
    print(f"  - Matrix Dimensions: {side_length} x {side_length}")
    print(f"  - Total Numbers (N): {n:,}")
    print(f"  - Est. File Size:    ~{est_size_mb:.2f} MB")
    
    # Safety check for very large files
    if est_size_mb > 500:
        confirm = input(f"Warning: File will be large (~{est_size_mb:.0f} MB). Continue? (y/n): ")
        if confirm.lower() != 'y':
            print("Aborted.")
            return

    print(f"\nGenerating to '{filename}'...")

    # Generate Data
    with open(filename, "w") as f:
        for i in range(n):
            # Generate a random float between -100.0 and 100.0
            number = (random.random() * 200.0) - 100.0
            f.write(f"{number:.6f}\n")
            
            # Progress bar
            if n >= 100000 and i % 50000 == 0:
                percent = (i / n) * 100
                sys.stdout.write(f"\rProgress: {percent:.1f}%")
                sys.stdout.flush()

    print(f"\rProgress: 100.0%")
    print(f"Done! File saved as {filename}")

if __name__ == "__main__":
    generate_file()