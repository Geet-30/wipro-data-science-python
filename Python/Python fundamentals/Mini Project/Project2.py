# Project 2: Server Hosting Cost Calculator
# Calculate hosting costs for a PBLApp for Mobile

# Server cost per hour
cost_per_hour = 0.51

# Calculate costs for different time periods
cost_per_day = cost_per_hour * 24
cost_per_week = cost_per_day * 7
cost_per_month = cost_per_day * 30  # Assuming 30 days in a month

# Calculate how many days can operate with $918
budget = 918
days_with_budget = budget / cost_per_day

# Display the results
print("Server Hosting Cost Calculator")
print("=" * 50)
print(f"How much does it cost to operate one server per day? ${cost_per_day:.2f}")
print(f"How much does it cost to operate one server per week? ${cost_per_week:.2f}")
print(f"How much does it cost to operate one server per month? ${cost_per_month:.2f}")
print(f"How many days can I operate one server with $918? {days_with_budget:.2f} days")
