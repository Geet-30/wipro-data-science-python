# Data Structures Mini Project 1: People and Facts Dictionary
# Create and modify a dictionary of people and their interesting facts

# Create initial dictionary with people and facts
people_facts = {
    "Jeff": "Is afraid of Dogs.",
    "David": "Plays the piano.",
    "Jason": "Can fly an airplane."
}

# Display original list
print("Original List:")
for person, fact in people_facts.items():
    print(f"{person}: {fact}")

print()  # Blank line for readability

# Change a fact about one person (Jeff)
people_facts["Jeff"] = "Is afraid of heights."

# Add a new person and fact
people_facts["Jill"] = "Can hula dance."

# Display updated list
print("Updated List:")
for person, fact in people_facts.items():
    print(f"{person}: {fact}")
