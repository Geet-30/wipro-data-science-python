# Data Structures Mini Project 2: Runner-Up Score Finder
# Find the second highest score from a list of participant scores

# Sample scores from University Sports Day
scores = [2, 3, 6, 6, 5]

print(f"Given list: {scores}")

# Remove duplicates by converting to set, then back to list
unique_scores = list(set(scores))

# Sort in descending order
unique_scores.sort(reverse=True)

# The runner-up score is the second element (index 1)
runner_up = unique_scores[1]

print(f"The maximum score is {unique_scores[0]}, second maximum is {runner_up}.")
print(f"Runner-up score: {runner_up}")
