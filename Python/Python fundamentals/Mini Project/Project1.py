# Project 1: Transportation Suggestion Program
# This program suggests a mode of transportation based on travel distance

# Get user input
distance = float(input("How far would you like to travel in miles? "))

# Determine and display the appropriate transportation
if distance < 3:
    print("I suggest Bicycle to your destination.")
elif distance < 300:
    print("I suggest Motor-Cycle to your destination.")
else:
    print("I suggest Super-Car to your destination.")
