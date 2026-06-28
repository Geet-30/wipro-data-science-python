"""
Test Script for Project 2: Name Analyzer Module
Imports and tests the functions from project2 module.
"""

# Import the module
import project2


def main():
    """Main function to test the name analyzer functions."""
    # Get input from user
    name = input("Enter a name: ")
    
    # Test ispalindrome function
    if project2.ispalindrome(name):
        print("Yes it is a palindrome.")
    else:
        print("No it is not a palindrome.")
    
    # Test count_the_vowels function
    vowel_count = project2.count_the_vowels(name)
    print(f"No of vowels: {vowel_count}")
    
    # Test frequency_of_letters function
    frequency = project2.frequency_of_letters(name)
    formatted_frequency = project2.format_frequency(frequency)
    print(f"Frequency of letters: {formatted_frequency}")


if __name__ == "__main__":
    main()
