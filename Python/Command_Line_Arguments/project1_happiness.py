"""
Command Line Arguments Project 1: Happiness Calculator

Calculate happiness based on liked numbers, disliked numbers, and given numbers.
Takes three command line arguments:
1. String of liked numbers (separated by hyphens)
2. String of disliked numbers (separated by hyphens)
3. String of given numbers (separated by hyphens)

Usage:
    python project1_happiness.py "3-1" "5-7" "1-5-3-8"
"""

import sys


def parse_numbers(number_string):
    """
    Parse a hyphen-separated string into a set of numbers.
    
    Args:
        number_string (str): Hyphen-separated numbers
    
    Returns:
        set: Set of numbers as strings for fast lookup
    """
    return set(number_string.split('-'))


def calculate_happiness(liked_numbers, disliked_numbers, given_numbers):
    """
    Calculate final happiness based on liked, disliked, and given numbers.
    
    Args:
        liked_numbers (set): Set of numbers that increase happiness
        disliked_numbers (set): Set of numbers that decrease happiness
        given_numbers (list): List of numbers to process
    
    Returns:
        int: Final happiness value
    """
    happiness = 0
    
    for number in given_numbers:
        if number in liked_numbers:
            happiness += 1
        elif number in disliked_numbers:
            happiness -= 1
        # If number is in neither set, happiness doesn't change
    
    return happiness


def main():
    """Main function to process command line arguments and calculate happiness."""
    # Check if correct number of arguments are provided
    if len(sys.argv) != 4:
        print("Error: Please provide exactly 3 arguments")
        print("Usage: python project1_happiness.py <liked> <disliked> <given>")
        print('Example: python project1_happiness.py "3-1" "5-7" "1-5-3-8"')
        sys.exit(1)
    
    # Get command line arguments
    liked_string = sys.argv[1]
    disliked_string = sys.argv[2]
    given_string = sys.argv[3]
    
    # Parse the strings into sets and list
    liked_numbers = parse_numbers(liked_string)
    disliked_numbers = parse_numbers(disliked_string)
    given_numbers = given_string.split('-')
    
    # Calculate happiness
    final_happiness = calculate_happiness(liked_numbers, disliked_numbers, given_numbers)
    
    # Output the result
    print(final_happiness)


if __name__ == "__main__":
    main()
