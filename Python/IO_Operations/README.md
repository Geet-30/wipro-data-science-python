# IO Operations Projects

## Project 1: Find the Secret Message

Decode a secret meeting time and place from a text file using file analysis techniques.

### Challenge
Your friend sent you a text file with a secret message about where and when to meet. You must find it without manually reading the content!

### Decoding Rules

**Meeting Time:**
- Count the number of lines in the file
- This number represents the meeting hour (1-24)
- Convert to 12-hour format:
  - 1-11: Add "AM"
  - 12: "12 PM"
  - 13-24: Subtract 12 and add "PM"

**Meeting Place:**
- Find the word that appears most frequently
- Add "Street" to it
- Example: "Park" → "Park Street"

### Features
✅ Automatic line counting  
✅ Intelligent word frequency analysis  
✅ Case-insensitive word matching  
✅ Regex-based word extraction  
✅ 12-hour time format conversion  
✅ Error handling for missing files  

### Usage

```bash
python project1_find_secret.py <filename>
```

### Examples

**Example 1:**
```bash
python project1_find_secret.py sample1.txt
```
**Output:**
```
Meeting time: 9 AM
Meeting place: Park Street
```

**Explanation:**
- File has 9 lines → 9 AM
- "Park" appears 15 times (most frequent)
- Meeting: 9 AM at Park Street

**Example 2:**
```bash
python project1_find_secret.py sample2.txt
```
**Output:**
```
Meeting time: 8 PM
Meeting place: Apollo Street
```

**Explanation:**
- File has 20 lines → 20 - 12 = 8 PM
- "Apollo" appears 25 times (most frequent)
- Meeting: 8 PM at Apollo Street

### Code Highlights

**Efficient Line Counting:**
```python
def count_lines(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        return sum(1 for line in file)
```

**Smart Word Frequency Analysis:**
```python
def find_most_frequent_word(filename):
    word_count = Counter()
    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            words = re.findall(r'\b[A-Za-z]+\b', line)
            words = [word.capitalize() for word in words]
            word_count.update(words)
    return word_count.most_common(1)[0]
```

**Time Conversion Logic:**
```python
def convert_to_12_hour_format(hour):
    if hour == 12:
        return "12 PM"
    elif hour > 12:
        return f"{hour - 12} PM"
    else:
        return f"{hour} AM"
```

### Sample Files Included
- `sample1.txt` - Cricket-themed text (9 lines, Park appears most)
- `sample2.txt` - Royal Enfield text (20 lines, Apollo appears most)

### Technical Details
- Uses `Counter` from collections for efficient frequency counting
- Regex pattern `\b[A-Za-z]+\b` extracts clean words
- Case-insensitive matching via `.capitalize()`
- UTF-8 encoding support for international characters
