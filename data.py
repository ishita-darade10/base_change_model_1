# data.py
import random

# Allowed bases (2 to 16)
BASES = list(range(2, 17))

def decimal_to_base(n, base):
    """Convert decimal number n to a string in the given base."""
    digits = "0123456789ABCDEF"
    result = ""
    while n > 0:
        result = digits[n % base] + result
        n //= base
    return result or "0"



# data.py - change generate_example()
def generate_example(max_n=255):
    N = random.randint(1, max_n)
    base = random.choice(range(2, 17))
    representation = decimal_to_base(N, base)
    k = random.randint(1, len(representation))

    answer = representation[k-1]
    input_text = f"{N} {base} {k} ->"  # simpler input
    target_text = answer
    return input_text, target_text


def build_dataset(num_samples=200000, max_n=100000): 
    """Build dataset of (input, target) pairs."""
    data = [generate_example(max_n) for _ in range(num_samples)]
    return data

