# Exception Handling Projects

## Project 1: Purchase Analyzer

Analyze supermarket purchase receipts from text files with comprehensive exception handling.

### Problem Statement
You saved your supermarket purchase details in a text file. Now you need to calculate:
- How many items did you purchase?
- How many items are free?
- What is the total amount you had to pay?
- What is the discount amount?
- What is the final amount after discount?

### File Format
- Each line contains one item's details
- Format: `ItemName Price` (separated by space)
- Free items: `ItemName Free`
- Discount: `Discount Amount`
- Blank lines are allowed and ignored

### Exception Handling Features

**File-Related Exceptions:**
- ✅ `FileNotFoundError` - Handles missing files gracefully
- ✅ `PermissionError` - Handles permission denied errors
- ✅ `IOError` - Handles general I/O errors

**Data Parsing Exceptions:**
- ✅ `ValueError` - Handles invalid price values
- ✅ Malformed lines - Skips and continues processing
- ✅ Empty lines - Ignores gracefully

**User Input Exceptions:**
- ✅ `KeyboardInterrupt` - Handles Ctrl+C gracefully
- ✅ Generic exceptions - Catches unexpected errors

### Usage

```bash
python project1_purchase.py
```

The program will prompt you for the filename.

### Examples

**Example 1:**
```
Enter the file name: Purchase-1
No of items purchased: 3
No of free items: 0
Amount to pay: 135
Discount given: 5
Final amount paid: 130
```

**File Content (Purchase-1.txt):**
```
Chocolate 50
Biscuit 35
Icecream 50

Discount 5
```

**Example 2:**
```
Enter the file name: Purchase-2
No of items purchased: 5
No of free items: 2
Amount to pay: 485
Discount given: 80
Final amount paid: 405
```

**File Content (Purchase-2.txt):**
```
Chocolate 50
Biscuit 35
Icecream 50
Rice 100
Chicken 250

Perfume Free
Soup Free

Discount 80
```

### Code Architecture

**Class-Based Design:**
```python
class PurchaseAnalyzer:
    - parse_line()      # Parse individual lines
    - analyze_file()    # Process entire file
    - display_results() # Show calculated results
```

**Key Methods:**

1. **parse_line()** - Robust line parsing
   - Handles discount lines
   - Identifies free items
   - Validates price values
   - Skips malformed data

2. **analyze_file()** - Safe file processing
   - Try-except blocks for file operations
   - Line-by-line error handling
   - Continues processing on errors

3. **display_results()** - Clean output formatting

### Exception Handling Strategy

**Layered Protection:**
```python
try:
    # Main operation
    with open(filename, 'r') as file:
        for line in file:
            try:
                # Parse individual line
                result = self.parse_line(line)
            except Exception as e:
                # Handle line-level errors
                print(f"Warning: {e}")
                continue
except FileNotFoundError:
    # Handle missing file
except PermissionError:
    # Handle permission issues
except Exception as e:
    # Handle unexpected errors
```

### Input Flexibility

**Automatic File Extension:**
- Input: `Purchase-1` → Opens: `Purchase-1.txt`
- Input: `Purchase-1.txt` → Opens: `Purchase-1.txt`

**Case Insensitivity:**
- `Free`, `free`, `FREE` all recognized
- `Discount`, `discount`, `DISCOUNT` all recognized

### Error Recovery

**Graceful Degradation:**
- Invalid lines are skipped with warnings
- Processing continues for valid data
- Partial results displayed even if some lines fail

**User-Friendly Messages:**
```
Warning: Invalid price 'abc' for item 'Chips', skipping
Error: File 'Purchase-3.txt' not found.
Please check the file name and try again.
```

### Testing

**Test Cases Included:**
1. `Purchase-1.txt` - Basic purchase (3 items, 1 discount)
2. `Purchase-2.txt` - Complex purchase (5 items, 2 free, 1 discount)

**Create Custom Test Files:**
```
Item1 100
Item2 50
Free Item Free
Discount 20
```

### Advanced Features

- **Robust parsing**: Handles multi-word item names
- **Blank line tolerance**: Skips empty lines gracefully
- **Type safety**: Converts to appropriate data types
- **Input validation**: Checks for valid numeric values
- **Error logging**: Warns about parsing issues
- **Clean output**: Integer formatting for amounts

### Technical Highlights

```python
# Multi-word item name support
parts = line.split()
item_name = ' '.join(parts[:-1])  # Everything except last part
price_str = parts[-1]              # Last part is price

# Safe price parsing
try:
    price = float(price_str)
except ValueError:
    print(f"Warning: Invalid price, skipping")
    return None

# Context manager for automatic file closing
with open(filename, 'r', encoding='utf-8') as file:
    # Process file
    pass  # File automatically closed
```
