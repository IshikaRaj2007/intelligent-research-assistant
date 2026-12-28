
import numpy as np

# Creating two vectors
A = np.array([2, 3])
B = np.array([4, 5])

print("Vector A:", A)
print("Vector B:", B)

# Vector addition
print("Addition:", A + B)

# Vector subtraction
print("Subtraction:", A - B)

# Scalar multiplication
print("Scalar multiplication:", 3 * A)

# Dot product
dot_product = np.dot(A, B)
print("Dot product:", dot_product)

# Vector magnitude
magnitude = np.linalg.norm(A)
print("Magnitude of A:", magnitude)

# Vector normalization
normalized_A = A / magnitude
print("Normalized A:", normalized_A)

# Verify normalized magnitude
print("Normalized magnitude:",
      np.linalg.norm(normalized_A))
