"""
Functions/Modules/Packages Project 1: Color Sorter
Accepts a hyphen-separated sequence of colors and returns them sorted alphabetically.
"""


def sort_colors(color_sequence):
    """
    Sort a hyphen-separated sequence of colors alphabetically.
    
    Args:
        color_sequence (str): Hyphen-separated color names (all lowercase or all uppercase)
    
    Returns:
        str: Hyphen-separated color names sorted alphabetically
    
    Examples:
        >>> sort_colors("green-red-yellow-black-white")
        'black-green-red-white-yellow'
        
        >>> sort_colors("PINK-BLUE-TAN-PURPLE")
        'BLUE-PINK-PURPLE-TAN'
    """
    # Split the string by hyphen to get individual colors
    colors = color_sequence.split('-')
    
    # Sort the colors alphabetically
    colors.sort()
    
    # Join them back with hyphens
    return '-'.join(colors)


def main():
    """Main function to handle user input and display output."""
    # Get input from user
    color_input = input("Enter hyphen-separated colors: ")
    
    # Sort the colors
    sorted_colors = sort_colors(color_input)
    
    # Display the result
    print(f"Sorted colors: {sorted_colors}")


if __name__ == "__main__":
    main()
