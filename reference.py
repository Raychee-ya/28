# class DigitClassificationModel(Module):
#     """
#     A model for handwritten digit classification using the MNIST dataset.

#     Each handwritten digit is a 28x28 pixel grayscale image, which is flattened
#     into a 784-dimensional vector for the purposes of this model. Each entry in
#     the vector is a floating point number between 0 and 1.

#     The goal is to sort each digit into one of 10 classes (number 0 through 9).

#     (See RegressionModel for more information about the APIs of different
#     methods here. We recommend that you implement the RegressionModel before
#     working on this part of the project.)
#     """

#     def __init__(self):
#         # Initialize your model parameters here
#         super().__init__()
#         input_size = 28 * 28
#         output_size = 10
#         "*** YOUR CODE HERE ***"
#         hidden_size = 128

#         self.w1 = Parameter(
#             tensor([
#                 ((i * 17 + j * 11 + 19) % 101) / 101.0 - 0.5
#                 for i in range(input_size)
#                 for j in range(hidden_size)
#             ]).reshape(input_size, hidden_size) * 0.02
#         )

#         self.w2 = Parameter(
#             tensor([
#                 ((i * 23 + j * 7 + 13) % 89) / 89.0 - 0.5
#                 for i in range(hidden_size)
#                 for j in range(output_size)
#             ]).reshape(hidden_size, output_size) * 0.02
#         )

#         self.b1 = Parameter(tensor([0.0] * hidden_size).reshape(1, hidden_size))
#         self.b2 = Parameter(tensor([0.0] * output_size).reshape(1, output_size))
    
    
#     def forward(self, x):
#         """
#         Runs the model for a batch of examples.

#         Your model should predict a node with shape (batch_size x 10),
#         containing scores. Higher scores correspond to greater probability of
#         the image belonging to a particular class.

#         Inputs:
#             x: a tensor with shape (batch_size x 784)
#         Output:
#             A node with shape (batch_size x 10) containing predicted scores
#                 (also called logits)
#         """
#         """ YOUR CODE HERE """
#         h = relu(matmul(x, self.w1) + self.b1)
#         return matmul(h, self.w2) + self.b2
