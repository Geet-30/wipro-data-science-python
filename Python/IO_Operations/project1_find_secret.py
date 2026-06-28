"""
IO Operations Project 1: Find the Secret Message

Analyze a text file to find meeting time and place without reading the content directly.
- Meeting time: Determined by the number of lines in the file
- Meeting place: Word appearing most frequently (converted to Street name)

Usage:
    python project1_find_secret.py Sample.txt
"""

import sys
from collections import Counter
import re


def count_lines(filename):
    """
    Count the number of lines in a file.
    
    Args:
        filename (str): Path to the file
    
    Returns:
        int: Number of lines in the file
    """
    with open(filename, 'r', encoding='utf-8') as file:
        return sum(1 for line in file)


def convert_to_12_hour_format(hour):
    """
    Convert hour to 12-hour format with AM/PM.
    
    Args:
        hour (int): Hour in 24-hour format (1-24)
    
    Returns:
        str: Time in 12-hour format (e.g., "3 PM", "10 AM")
    """
    if hour == 12:
        return "12 PM"
    elif hour > 12:
        return f"{hour - 12} PM"
    else:
        return f"{hour} AM"


def find_most_frequent_word(filename):
    """
    Find the word that appears most frequently in the file.
    
    Args:
        filename (str): Path to the file
    
    Returns:
        tuple: (most_frequent_word, count)
    """
    word_count = Counter()
    
    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            # Extract words using regex (letters only, case-insensitive)
            words = re.findall(r'\b[A-Za-z]+\b', line)
            
            # Convert to title case for consistent counting
            words = [word.capitalize() for word in words]
            
            # Count each word
            word_count.update(words)
    
    # Get the most common word
    if word_count:
        most_common = word_count.most_common(1)[0]
        return most_common[0], most_common[1]
    
    return None, 0


def find_secret_message(filename):
    """
    Decode the secret message from the file.
    
    Args:
        filename (str): Path to the file
    
    Returns:
        tuple: (meeting_time, meeting_place)
    """
    # Find meeting time based on number of lines
    num_lines = count_lines(filename)
    meeting_time = convert_to_12_hour_format(num_lines)
    
    # Find meeting place based on most frequent word
    most_frequent_word, count = find_most_frequent_word(filename)
    meeting_place = f"{most_frequent_word} Street"
    
    return meeting_time, meeting_place, num_lines, count


def main():
    """Main function to process the file and reveal the secret."""
    # Check if filename is provided
    if len(sys.argv) != 2:
        print("Usage: python project1_find_secret.py <filename>")
        sys.exit(1)
    
    filename = sys.argv[1]
    
    try:
        # Decode the secret message
        meeting_time, meeting_place, num_lines, word_count = find_secret_message(filename)
        
        # Display the results
        print(f"Meeting time: {meeting_time}")
        print(f"Meeting place: {meeting_place}")
        
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
