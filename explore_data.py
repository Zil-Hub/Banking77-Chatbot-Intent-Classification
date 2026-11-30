
import matplotlib.pyplot as plt
import pandas as pd

# Load the BANKING77 datasets
train_data = pd.read_csv("data/banking77_train.csv")
test_data = pd.read_csv("data/banking77_test.csv")

# Display dataset dimensions
print("Training dataset shape:", train_data.shape)
print("Testing dataset shape:", test_data.shape)

# Display column names
print("\nColumns:")
print(train_data.columns.tolist())

# Display the first five training examples
print("\nFirst five training examples:")
print(train_data.head())

# Check for missing values
print("\nMissing values:")
print(train_data.isnull().sum())


# Count the unique intent categories
print("\nNumber of unique training categories:")
print(train_data["category"].nunique())

# Count examples in each category
category_counts = train_data["category"].value_counts()

print("\nExamples per category:")
print(category_counts)

# Display basic statistics
print("\nCategory distribution summary:")
print(category_counts.describe())

# Check missing values in the test dataset
print("\nMissing values in test dataset:")
print(test_data.isnull().sum())

# Check categories in both datasets
print("\nNumber of unique test categories:")
print(test_data["category"].nunique())


# Count and sort examples in each category
category_counts = train_data["category"].value_counts().sort_values()

# Create horizontal bar chart
plt.figure(figsize=(12, 20))
category_counts.plot(kind="barh")

# Add labels and title
plt.title("BANKING77 Training Dataset: Intent Distribution")
plt.xlabel("Number of Examples")
plt.ylabel("Intent Category")

plt.tight_layout()

# Save graph in the main project folder
plt.savefig("graphs/category_distribution.png", dpi=300)

# Display graph
plt.show()
