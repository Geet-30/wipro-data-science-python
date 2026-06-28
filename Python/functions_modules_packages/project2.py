"""
Name Analyzer Module
Contains functions to analyze names: palindrome check, vowel count, and letter frequency.
"""


def ispalindrome(name):
    """
    Check if a name is a palindrome (ignoring spaces).
    
    Args:
        name (str): The name to check
    
    Returns:
        bool: True if palindrome, False otherwise
    """
    # Remove spaces for palindrome check
    cleaned_name = name.replace(" ", "")
    
    # Check if the name reads the same forwards and backwards
    return cleaned_name == cleaned_name[::-1]


def count_the_vowels(name):
    """
    Count the number of vowels in a name.
    
    Args:
        name (str): The name to analyze
    
    Returns:
        int: Number of vowels in the name
    """
    vowels = "aeiouAEIOU"
    count = 0
    
    for char in name:
        if char in vowels:
            count += 1
    
    return count


def frequency_of_letters(name):
    """
    Calculate the frequency of each letter in a name (excluding spaces).
    
    Args:
        name (str): The name to analyze
    
    Returns:
        dict: Dictionary with letters as keys and their frequencies as values
    """
    frequency = {}
    
    for char in name:
        # Skip spaces
        if char == " ":
            continue
        
        # Count the frequency of each letter
        if char in frequency:
            frequency[char] += 1
        else:
            frequency[char] = 1
    
    return frequency


def format_frequency(frequency_dict):
    """
    Format the frequency dictionary as a string for display.
    
    Args:
        frequency_dict (dict): Dictionary with letter frequencies
    
    Returns:
        str: Formatted string like "b-2, o-1, b-1"
    """
    # Create list of "letter-count" pairs
    pairs = [f"{letter}-{count}" for letter, count in frequency_dict.items()]
    
    # Join them with commas and spaces
    return ", ".join(pairs)
