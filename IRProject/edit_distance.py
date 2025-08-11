import numpy as np

class EditDistance:
    """
    A class to calculate edit distance between two strings with configurable costs
    for insert, delete, and substitute operations.
    """
    
    def __init__(self, insert_cost: float = 1.0, delete_cost: float = 1.0, substitute_cost: float = 1.0):
        """
        Initialize with custom costs for each edit operation.
        
        Args:
            insert_cost: Cost of inserting a character
            delete_cost: Cost of deleting a character
            substitute_cost: Cost of substituting a character
        """
        self.insert_cost = insert_cost
        self.delete_cost = delete_cost
        self.substitute_cost = substitute_cost
    
    def calculate(self, source: str, target: str) -> float:
        """
        Calculate the edit distance between source and target strings.
        
        Args:
            source: Source string
            target: Target string
            
        Returns:
            The minimum edit distance
        """
        # Convert strings to lowercase for case-insensitive comparison
        source = source.lower()
        target = target.lower()
        
        # Initialize the distance matrix
        m, n = len(source), len(target)
        dp = np.zeros((m + 1, n + 1))
        
        # Base cases: empty strings
        for i in range(m + 1):
            dp[i, 0] = i * self.delete_cost
        
        for j in range(n + 1):
            dp[0, j] = j * self.insert_cost
        
        # Fill the matrix
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if source[i-1] == target[j-1]:
                    # No cost if characters match
                    dp[i, j] = dp[i-1, j-1]
                else:
                    # Calculate cost of each operation and take the minimum
                    insert = dp[i, j-1] + self.insert_cost
                    delete = dp[i-1, j] + self.delete_cost
                    substitute = dp[i-1, j-1] + self.substitute_cost
                    dp[i, j] = min(insert, delete, substitute)
        
        return dp[m, n]