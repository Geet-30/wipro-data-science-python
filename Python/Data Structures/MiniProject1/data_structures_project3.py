# Data Structures Project 3: Student Records and Average Calculator

# Dictionary to store student records
# Key: Student name, Value: List of marks [Math, Physics, Chemistry]
students = {}

# Get number of students
n = int(input("Enter the number of students: "))

# Input student records
for i in range(n):
    name = input("Enter student name: ")
    math_marks = float(input("Enter Math marks: "))
    physics_marks = float(input("Enter Physics marks: "))
    chemistry_marks = float(input("Enter Chemistry marks: "))
    
    # Store marks in a list as the value for the student's name key
    students[name] = [math_marks, physics_marks, chemistry_marks]

# Query student name
query_name = input("Enter a name: ")

# Calculate and display average
if query_name in students:
    marks = students[query_name]
    average = sum(marks) / len(marks)
    print(f"Average percentage mark: {int(average)}")
else:
    print(f"Student '{query_name}' not found in records.")
