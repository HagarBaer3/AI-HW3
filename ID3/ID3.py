import math

from DecisonTree import Leaf, Question, DecisionNode, class_counts
from utils import *

"""
Make the imports of python packages needed
"""


class ID3:
    def __init__(self, label_names: list,  target_attribute='diagnosis'):
        self.label_names = label_names
        self.target_attribute = target_attribute
        self.tree_root = None
        self.used_features = set()

    @staticmethod
    def entropy(rows: np.ndarray, labels: np.ndarray):
        """
        Calculate the entropy of a distribution for the classes probability values.
        :param rows: array of samples
        :param labels: rows data labels.
        :return: entropy value.
        """
        # TODO:
        #  Calculate the entropy of the data as shown in the class.
        #  - You can use counts as a helper dictionary of label -> count, or implement something else.

        counts = class_counts(rows, labels)

        # ====== YOUR CODE: ======
        impurity = 0
        num_sample = len(rows)
        impurity = -sum((count / num_sample) * np.log2(count / num_sample)
                        for count in counts.values() if count > 0)
        # ========================

        return impurity

    def get_question(self, question_idx):
        if not self.label_names or question_idx >= len(self.label_names):
            return f"Feature {question_idx}"  # Default fallback

        if self.target_attribute not in self.label_names:
            return self.label_names[question_idx]

        target_idx = self.label_names.index(self.target_attribute)

        if question_idx < target_idx:
            return self.label_names[question_idx]
        elif question_idx + 1 < len(self.label_names):
            return self.label_names[question_idx + 1]        
        if question_idx < 0 or question_idx >= len(self.label_names):
            return f"Feature {question_idx}"
        

        return f"Feature {question_idx}"  # Fallback case

    def info_gain(self, left, left_labels, right, right_labels, current_uncertainty):
        """
        Calculate the information gain, as the uncertainty of the starting node, minus the weighted impurity of
        two child nodes.
        :param left: the left child rows.
        :param left_labels: the left child labels.
        :param right: the right child rows.
        :param right_labels: the right child labels.
        :param current_uncertainty: the current uncertainty of the current node
        :return: the info gain for splitting the current node into the two children left and right.
        """
        # TODO:
        #  - Calculate the entropy of the data of the left and the right child.
        #  - Calculate the info gain as shown in class.
        assert (len(left) == len(left_labels)) and (len(right) == len(right_labels)), \
            'The split of current node is not right, rows size should be equal to labels size.'

        info_gain_value = current_uncertainty
        # ====== YOUR CODE: ======
        total_size = len(left) + len(right)
        for child_samples_rows, child_samples_labels in zip([left, right], [left_labels, right_labels]):
            num_sample = len(child_samples_rows)
            current_child_entropy = self.entropy(child_samples_rows, child_samples_labels)
            p = num_sample / total_size

            info_gain_value -= p * current_child_entropy
        # ========================

        return info_gain_value

    def partition(self, rows, labels, question: Question, current_uncertainty):
        """
        Partitions the rows by the question.
        :param rows: array of samples
        :param labels: rows data labels.
        :param question: an instance of the Question which we will use to partition the data.
        :param current_uncertainty: the current uncertainty of the current node
        :return: Tuple of (gain, true_rows, true_labels, false_rows, false_labels)
        """
        # TODO:
        #   - For each row in the dataset, check if it matches the question.
        #   - If so, add it to 'true rows', otherwise, add it to 'false rows'.
        #   - Calculate the info gain using the `info_gain` method.

        gain, true_rows, true_labels, false_rows, false_labels = None, None, None, None, None
        assert len(rows) == len(labels), 'Rows size should be equal to labels size.'

        # ====== YOUR CODE: ======
        true_indexes = []
        false_indexes = []
        for i, row in enumerate(rows):
            if question.match(row):
                true_indexes.append(i)
            else:
                false_indexes.append(i)
        true_rows = rows[true_indexes]
        true_labels = labels[true_indexes]
        false_rows = rows[false_indexes]
        false_labels = labels[false_indexes]

        gain = self.info_gain(true_rows, true_labels, false_rows, false_labels, current_uncertainty)
        # ========================

        return gain, true_rows, true_labels, false_rows, false_labels

    def find_best_split(self, rows, labels):
        """
        Find the best question to ask by iterating over every feature / value and calculating the information gain.
        :param rows: array of samples
        :param labels: rows data labels.
        :return: Tuple of (best_gain, best_question, best_true_rows, best_true_labels, best_false_rows, best_false_labels)
        """
        # TODO:
        #   - For each feature of the dataset, build a proper question to partition the dataset using this feature.
        #   - find the best feature to split the data. (using the `partition` method)
        best_gain = - math.inf  # keep track of the best information gain
        best_question = None  # keep train of the feature / value that produced it
        best_false_rows, best_false_labels = None, None
        best_true_rows, best_true_labels = None, None
        current_uncertainty = self.entropy(rows, labels)

        # ====== YOUR CODE: ======

        num_features = rows.shape[1]  # Get number of features

        for col_idx in range(num_features):
            feature_values = rows[:, col_idx]  # Extract values of the current feature
            unique_values = np.unique(feature_values)  # Get unique feature values

            # Compute potential split thresholds as midpoints
            thresholds = (unique_values[:-1] + unique_values[1:]) / 2

            for threshold in thresholds:
                question_col_name = self.get_question(col_idx)
                question = Question(question_col_name, col_idx, threshold)

                gain, true_rows, true_labels, false_rows, false_labels = \
                    self.partition(rows, labels, question, current_uncertainty)

                if gain > best_gain or (gain == best_gain and col_idx > best_question.column_idx):  # Choose the best split based on max gain
                    best_gain = gain
                    best_question = question
                    best_true_rows, best_true_labels = true_rows, true_labels
                    best_false_rows, best_false_labels = false_rows, false_labels

        # ========================

        return best_gain, best_question, best_true_rows, best_true_labels, best_false_rows, best_false_labels

    def build_tree(self, rows, labels):
        """
        Build the decision Tree in recursion.
        :param rows: array of samples
        :param labels: rows data labels.
        :return: a Question node, This records the best feature / value to ask at this point, depending on the answer. 

        """
        # TODO:
        #   - Try partitioning the dataset using the feature that produces the highest gain.
        #   - Recursively build the true, false branches.
        #   - Build the Question node which contains the best question with true_branch, false_branch as children
        best_question = None
        true_branch, false_branch = None, None

        # ====== YOUR CODE: ======
        if len(set(labels)) == 1 or len(rows[0]) == 0:
            return Leaf(rows, labels)

        best_gain, best_question, best_true_rows, best_true_labels, best_false_rows, best_false_labels = self.find_best_split(rows, labels)

        if best_gain == 0:
            return Leaf(rows, labels)

        # Recursively call - build true branch
        true_branch = self.build_tree(best_true_rows, best_true_labels)

        # Recursively call - build false branch
        false_branch = self.build_tree(best_false_rows, best_false_labels)
        # ========================

        return DecisionNode(best_question, true_branch, false_branch)

    def fit(self, x_train, y_train):
        """
        Trains the ID3 model. By building the tree.
        :param x_train: A labeled training data.
        :param y_train: training data labels.
        """
        # TODO: Build the tree that fits the input data and save the root to self.tree_root

        # ====== YOUR CODE: ======
        self.tree_root = self.build_tree(x_train, y_train)
        # ========================

    def predict_sample(self, row, node: DecisionNode or Leaf = None):
        """
        Predict the most likely class for single sample in subtree of the given node.
        :param row: vector of shape (1,D).
        :return: The row prediction.
        """
        # TODO: Implement ID3 class prediction for set of data.
        #   - Decide whether to follow the true-branch or the false-branch.
        #   - Compare the feature / value stored in the node, to the example we're considering.

        if node is None:
            node = self.tree_root
        prediction = None

        # ====== YOUR CODE: ======

        if isinstance(node, Leaf):
            # Find the class with the highest frequency
            highest_freq = max(node.predictions.values())
            # Collect all classes that have the maximum frequency
            predictions = [cls for cls, current_freq in node.predictions.items() if current_freq == highest_freq]
            # If there is only one class with the maximum frequency, return it
            if len(predictions) == 1:
                prediction = predictions[0]
            else:
                #If there's a tie (e.g., 50-50 split), pick the lexicographically larger class
                prediction = max(predictions)
        else:
            # Evaluate whether the current sample matches the question in the node
            if node.question.match(row):
                prediction = self.predict_sample(row, node.true_branch)
            else:
                prediction = self.predict_sample(row, node.false_branch)
        # ========================

        return prediction

    def predict(self, rows):
        """
        Predict the most likely class for each sample in a given vector.
        :param rows: vector of shape (N,D) where N is the number of samples.
        :return: A vector of shape (N,) containing the predicted classes.
        """
        # TODO:
        #  Implement ID3 class prediction for set of data.

        y_pred = None

        # ====== YOUR CODE: ======
        y_pred = np.array([self.predict_sample(sample) for sample in rows])
        # ========================

        return y_pred
