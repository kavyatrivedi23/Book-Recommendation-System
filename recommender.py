# Import required libraries
import pandas as pd  # For handling and analyzing data (like tables)
from sklearn.feature_extraction.text import TfidfVectorizer  # To convert text into numerical data
from sklearn.metrics.pairwise import linear_kernel  # To calculate similarity between books

# 1. Load data
# Load the first 50,000 rows from the CSV file containing book data
df = pd.read_csv("data/Best_Books_Ever.csv", low_memory=False).head(50000)

# Clean up the book titles and descriptions
# Fill missing titles/descriptions with empty strings, convert to string, and remove extra spaces
df["title"] = df["title"].fillna("").astype(str).str.strip()
df["description"] = df["description"].fillna("").astype(str)

# 2. Vectorize descriptions
# Convert the text of descriptions into numbers that the computer can understand
# It removes common English words like "the", "and", etc.
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["description"])  # Create a matrix of numbers from descriptions

# Function to get book recommendations based on a title
def get_recommendations(title):
    # Convert input to lowercase and remove extra spaces for easier matching
    search_title = title.lower().strip()
    
    # Try to find a book with the exact same title
    match = df[df["title"].str.lower() == search_title]
    
    # If exact match is not found, try finding a book that contains the typed words
    if match.empty:
        match = df[df["title"].str.lower().str.contains(search_title, na=False)]
    
    # If no book is found at all, show an error message
    if match.empty:
        print("Error: Book title not found. Please check the spelling.")
        return

    # Take the first matching book
    idx = match.index[0]

    # Calculate similarity between the selected book and all other books
    cosine_sim = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()

    # Find indices of the 5 most similar books (skip the first one because it's the same book)
    sim_indices = cosine_sim.argsort()[::-1][1:6]

    # Print the selected book's details
    print("\nSelected Book: " + str(df.iloc[idx]["title"]))
    print("Author: " + str(df.iloc[idx]["author"]))
    print(" " * 20)  # Just adds some space for readability

    # Print the recommended books
    print("Recommendations:")
    for i in sim_indices:
        print(" - " + str(df.iloc[i]["title"]) + " by " + str(df.iloc[i]["author"]))

# Main program loop
if __name__ == "__main__":
    print("Book Recommendation System Loaded.")
    while True:
        query = input("\nEnter a book title or type exit: ")  # Ask user for a book title
        if query.lower() == "exit":  # Stop the program if user types "exit"
            break
        get_recommendations(query)  # Show recommendations for the entered book
