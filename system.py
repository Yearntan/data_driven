"""Baseline classification system.

Solution outline for the COM2004/3004 assignment.

This solution will run but the dimensionality reduction and
the classifier are not doing anything useful, so it will
produce a very poor result.

version: v1.0
"""
from typing import List

import numpy as np
import scipy.linalg
from scipy.ndimage import median_filter
from scipy.signal import convolve2d

N_DIMENSIONS = 10

# def normalize(data):
#     mean = np.mean(data, axis=0)
#     std = np.std(data, axis=0)
#     normalized_data = (data - mean) / std
#     return np.array(normalized_data, dtype=np.float64)

def cal_cos_sim(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Calculate the cosine similarity between two sets of feature vectors.

    Args:
        train (np.ndarray): 2-D array storing the training feature vectors.
        test (np.ndarray): 2-D array storing the test feature vectors.

    Returns:
        np.ndarray: A 2-D array storing the cosine similarity between each pair of feature vectors.
    """
    # Calculates the dot product between the training and test feature vectors
    dot_product = np.dot(train, test.T)

    # Calculates the magnitude of the training feature vectors
    train_magnitude = np.linalg.norm(train, axis=1)

    # Calculates the magnitude of the test feature vectors
    test_magnitude = np.linalg.norm(test, axis=1)

    # Calculates the cosine similarity between each pair of feature vectors
    cos_sim = dot_product / np.outer(train_magnitude, test_magnitude)

    return cos_sim

def get_weigthing(position):
    # Check if position is tuple of length 2
    if not isinstance(position, tuple) or len(position) != 2:
        raise ValueError("position must be a tuple of length 2")
    
    row, col = position

    # Number of rows is 8
    num_rows = 8

    # Calculates absolute distance of row from centre of board
    row_distance = abs(row - num_rows/2)

    # Calculate weigthing vased on row distance
    # Weigthing increases linearly with row distance from centre of board
    weigthing = 1 + 1.2 * (row_distance / (num_rows/2))

    return weigthing

def classify(train: np.ndarray, train_labels: np.ndarray, test: np.ndarray) -> List[str]:
    """Classify a set of feature vectors using a training set.

    This dummy implementation simply returns the empty square label ('.')
    for every input feature vector in the test data.

    Note, this produces a surprisingly high score because most squares are empty.

    Args:
        train (np.ndarray): 2-D array storing the training feature vectors.
        train_labels (np.ndarray): 1-D array storing the training labels.
        test (np.ndarray): 2-D array storing the test feature vectors.

    Returns:
        list[str]: A list of one-character strings representing the labels for each square.
    """
    KNN = 5

    # Initialise empty list to store predictions
    predictions = []

    # Loops through each test vector and 
    for test_vector in test:
        # Calculate the Euclidean distance between the test vector and each training vector
        distances = np.linalg.norm(train - test_vector, axis=1)

        # Finds the indices of the K nearest neighbours
        k_indices = np.argpartition(distances, KNN)[:KNN]
        
        # Finds the labels of the K nearest neighbours
        k_labels = train_labels[k_indices]
        
        # Finds the most common label among the K nearest neighbours
        unique_classes, counts = np.unique(k_labels, return_counts=True)

        # Finds the index of the most common label
        max_count = np.argmax(counts)
        
        # Appends the most common label to the predictions list
        predictions.append(unique_classes[max_count])

    return predictions


def reduce_dimensions(data: np.ndarray, model: dict) -> np.ndarray:
    """Reduce the dimensionality of a set of feature vectors down to N_DIMENSIONS.

    The feature vectors are stored in the rows of 2-D array data, (i.e., a data matrix).
    The dummy implementation below simply returns the first N_DIMENSIONS columns.

    Args:
        data (np.ndarray): The feature vectors to reduce.
        model (dict): A dictionary storing the model data that may be needed.

    Returns:
        np.ndarray: The reduced feature vectors.
    """
    # Subtracts the mean of each feature (column) from the corresponding feature values. This is a step in data centering, which is often done before PCA.
    data = data - np.mean(data, axis=0)

    # Retrieves the eigenvectors from the model. 
    # These eigenvectors were computed during the training phase and represent the directions in the feature space along which the original data varies the most.    
    eigenvectors = model["top_eigenvectors"]

    # Project the data onto the top eigenvectors to reduce dimensions
    reduced_data = np.dot(data, eigenvectors)
    
    # Returns dimensional reduced data
    return reduced_data

def process_training_data(fvectors_train: np.ndarray, labels_train: np.ndarray) -> dict:
    """Process the labeled training data and return model parameters stored in a dictionary.

    Note, the contents of the dictionary are up to you, and it can contain any serializable
    data types stored under any keys. This dictionary will be passed to the classifier.

    Args:
        fvectors_train (np.ndarray): training data feature vectors stored as rows.
        labels_train (np.ndarray): the labels corresponding to the feature vectors.

    Returns:
        dict: a dictionary storing the model data.
    """

    # Initialise empty dictionary to store the model
    model = {}

    # SIGMA = 0.5
    # fvectors_train = scipy.ndimage.gaussian_filter(fvectors_train, sigma=SIGMA)

    # A median filter of size 3 is applied to each feature vector in the training data to remove noise.
    # 3 is chosen as it gives the best performance
    # fvectors_train = np.array([median_filter(fvector, size=3) for fvector in fvectors_train])

    # Calculates the covariance matrix of the training data
    covx = np.cov(fvectors_train, rowvar=False)

    # Stores number of features
    N = covx.shape[0]

    # Calculates the eigenvalues and eigenvectors of the covariance matrix
    # Only keeps 10 largest eigenvalues and their corresponding eigenvectors
    eigenval, eigenvec = scipy.linalg.eigh(covx, eigvals=(N-10,N-1))

    # Sorts eigenvectors in descending order
    eigenvec = np.fliplr(eigenvec)

    # Stores the top 10 eigenvectors in the model
    top_eigenvec = eigenvec[:, :N_DIMENSIONS]
    model["top_eigenvectors"] = top_eigenvec.tolist()

    # The mean of the training data is subtracted from each feature vector to center the data.
    fvectors_train = fvectors_train - np.mean(fvectors_train, axis=0)
    
    # Projects training data onto the top eigenvectors to reduce dimensions
    fvectors_train = np.dot(fvectors_train, top_eigenvec)

    # Stores the reduced training data and labels in the model
    model["fvectors_train"] = fvectors_train.tolist()
    model["labels_train"] = labels_train.tolist()

    return model
    


def images_to_feature_vectors(images: List[np.ndarray]) -> np.ndarray:
    """Takes a list of images (of squares) and returns a 2-D feature vector array.

    In the feature vector array, each row corresponds to an image in the input list.

    Args:
        images (list[np.ndarray]): A list of input images to convert to feature vectors.

    Returns:
        np.ndarray: An 2-D array in which the rows represent feature vectors.
    """
    h, w = images[0].shape
    n_features = h * w
    fvectors = np.empty((len(images), n_features))

    # Define 5x5 kernel for convolution
    kernel = np.array([
        [1, 4, 7, 4, 1],
        [4, 16, 26, 16, 4],
        [6, 26, 41, 26, 6],
        [4, 16, 26, 16, 4],
        [1, 4, 7, 4, 1]
    ]) / 256

    for i, image in enumerate(images):
        # Apply the convolution operation to the image using the defined kernel
        image = convolve2d(image, kernel, mode='same', boundary='symm')
        fvectors[i, :] = image.reshape(1, n_features)

    return fvectors


def classify_squares(fvectors_test: np.ndarray, model: dict) -> List[str]:
    """Run classifier on a array of image feature vectors presented in an arbitrary order.

    Note, the feature vectors stored in the rows of fvectors_test represent squares
    to be classified. The ordering of the feature vectors is arbitrary, i.e., no information
    about the position of the squares within the board is available.

    Args:
        fvectors_test (np.ndarray): An array in which feature vectors are stored as rows.
        model (dict): A dictionary storing the model data.

    Returns:
        list[str]: A list of one-character strings representing the labels for each square.
    """

    fvectors_train = np.array(model["fvectors_train"])
    labels_train = np.array(model["labels_train"])

    labels = classify(fvectors_train, labels_train, fvectors_test)

    return labels


def classify_boards(fvectors_test: np.ndarray, model: dict) -> List[str]:
    """Run classifier on a array of image feature vectors presented in 'board order'.

    The feature vectors for each square are guaranteed to be in 'board order', i.e.
    you can infer the position on the board from the position of the feature vector
    in the feature vector array.

    In the dummy code below, we just re-use the simple classify_squares function,
    i.e. we ignore the ordering.

    Args:
        fvectors_test (np.ndarray): An array in which feature vectors are stored as rows.
        model (dict): A dictionary storing the model data.

    Returns:
        list[str]: A list of one-character strings representing the labels for each square.
    """
    """ 
    I have considered a few approaches to make the classify board more robust.
    Firstly, the first and last row would less likely be pawns so when predicting, the classifier will make sure that there won’t be any pawns at those 2 rows which will increase the accuracy. 
    As the black pieces are more likely to appear on the top half of the board so I tried modifying weightings of black or white labels according to the current board position for example, increasing the weighting of white pieces towards the bottom of the board.  
    This is done by cal_cos_sim to let the classify focus on some regions of board, especially the top and bottom for the pawns and apply the weighthing to them. Another approach is to not consider the pieces such as King when they have been identified or a certain number of pieces are identified for example, if there are more than 8 black or 8 white pawns are predicted to prevent more incorrect predictions are made. 
    However, I have implemented and tried these approaches but it decreased the accuracy of the predictions and that’s why I have kept the programs the same to ensure the highest prediction possible. 
    """
    # predictions = []

    # fvectors_test = fvectors_test/200

    # for fvector in fvectors_test:
    #     prediction = classify(fvector, model)
    #     if fvector in range(0, 8):
    #         if prediction = 'p' or 'P'
    #             prediction = classify(fvector, model)
    #     elif fvector in range(56, 65):
    #         if prediction = 'p' or 'P'
    #             prediction = classify(fvector, model)
    #     else 
    #         prediction = classify(fvector, model)
    #     # Add the prediction to the list of predictions
    #     predictions.append(prediction)

    # # Initialize counters for black and white pawns
    # black_pawns = 0
    # white_pawns = 0

    # # Loop over each square in the board
    # for i, square in enumerate(board):
    #     # If the square is in the first or last row, don't classify it as a pawn
    #     if i < 8 or i >= 56:
    #         if square == 'p' or square == 'P':
    #             continue

    #     # Classify the square
    #     label = classify_square(square)

    #     # If the label is a black or white pawn, increment the respective counter
    #     if label == 'p':
    #         black_pawns += 1
    #     elif label == 'P':
    #         white_pawns += 1

    #     # If there are more than 8 black or white pawns, don't classify any more squares as pawns
    #     if black_pawns > 8 or white_pawns > 8:
    #         if label == 'p' or label == 'P':
    #             continue

    #     # Apply the weighting to the label based on the position
    #     weighting = get_weigthing(i)
    #     label = label * weighting

    #     # Assign the label to the square
    #     board[i] = label
    return classify_squares(fvectors_test, model)
    

    

    
