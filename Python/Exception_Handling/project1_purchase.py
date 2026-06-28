"""
Exception Handling Project 1: Purchase Analyzer

Analyze a purchase receipt file to calculate:
- Number of items purchased
- Number of free items
- Total amount to pay
- Discount amount
- Final amount after discount

Includes comprehensive exception handling for file operations and data parsing.
"""


class PurchaseAnalyzer:
    """Analyzes purchase data from a text file."""
    
    def __init__(self):
        """Initialize the purchase analyzer."""
        self.items_purchased = 0
        self.free_items = 0
        self.amount_to_pay = 0
        self.discount = 0
        self.final_amount = 0
    
    def parse_line(self, line):
        """
        Parse a single line from the purchase file.
        
        Args:
            line (str): Line containing item and price information
        
        Returns:
            tuple: (item_name, price) or None if invalid
        """
        # Strip whitespace
        line = line.strip()
        
        # Skip empty lines
        if not line:
            return None
        
        # Split by space
        parts = line.split()
        
        if len(parts) < 2:
            return None
        
        # Item name is everything except the last part
        item_name = ' '.join(parts[:-1])
        price_str = parts[-1]
        
        # Check if it's a discount line
        if item_name.lower() == "discount":
            try:
                discount_amount = float(price_str)
                return ("discount", discount_amount)
            except ValueError:
                print(f"Warning: Invalid discount value '{price_str}', treating as 0")
                return ("discount", 0)
        
        # Check if it's a free item
        if price_str.lower() == "free":
            return (item_name, "free")
        
        # Try to parse as a regular item with price
        try:
            price = float(price_str)
            return (item_name, price)
        except ValueError:
            print(f"Warning: Invalid price '{price_str}' for item '{item_name}', skipping")
            return None
    
    def analyze_file(self, filename):
        """
        Analyze the purchase file and calculate totals.
        
        Args:
            filename (str): Name of the file to analyze
        
        Returns:
            bool: True if analysis successful, False otherwise
        """
        try:
            # Try to open the file
            with open(filename, 'r', encoding='utf-8') as file:
                for line_number, line in enumerate(file, 1):
                    try:
                        result = self.parse_line(line)
                        
                        if result is None:
                            continue
                        
                        item_name, price = result
                        
                        # Handle discount
                        if item_name == "discount":
                            self.discount = price
                        # Handle free items
                        elif price == "free":
                            self.free_items += 1
                        # Handle regular items
                        else:
                            self.items_purchased += 1
                            self.amount_to_pay += price
                    
                    except Exception as e:
                        print(f"Warning: Error parsing line {line_number}: {e}")
                        continue
            
            # Calculate final amount
            self.final_amount = self.amount_to_pay - self.discount
            
            return True
        
        except FileNotFoundError:
            print(f"Error: File '{filename}' not found.")
            print("Please check the file name and try again.")
            return False
        
        except PermissionError:
            print(f"Error: Permission denied to read file '{filename}'.")
            return False
        
        except IOError as e:
            print(f"Error: Unable to read file '{filename}': {e}")
            return False
        
        except Exception as e:
            print(f"Unexpected error: {e}")
            return False
    
    def display_results(self):
        """Display the analysis results."""
        print(f"No of items purchased: {self.items_purchased}")
        print(f"No of free items: {self.free_items}")
        print(f"Amount to pay: {int(self.amount_to_pay)}")
        print(f"Discount given: {int(self.discount)}")
        print(f"Final amount paid: {int(self.final_amount)}")


def main():
    """Main function to run the purchase analyzer."""
    try:
        # Get filename from user
        filename = input("Enter the file name: ")
        
        # Add .txt extension if not provided
        if not filename.endswith('.txt'):
            filename += '.txt'
        
        # Create analyzer and process file
        analyzer = PurchaseAnalyzer()
        
        if analyzer.analyze_file(filename):
            analyzer.display_results()
        else:
            print("Analysis failed. Please check the file and try again.")
    
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
    
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


if __name__ == "__main__":
    main()
