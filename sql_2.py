import mysql.connector

# Connect to MySQL
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="M1e2h3u4l5@",
    database="university_students"
)

print("Connected successfully!")

# Create cursor
cursor = conn.cursor()

# Test query
cursor.execute("SELECT * FROM ecommerce_customer_segmentation")

for row in cursor.fetchall():
    print(row)

# Close connection
conn.close()
#2 Using SQLAlchemy (Recommended for Projects)
from sqlalchemy import create_engine
import pandas as pd

# Create engine
engine = create_engine("mysql+pymysql://root:your_password@localhost/your_database")

# Load data
df = pd.read_sql("SELECT * FROM ecommerce_customer_segmentation", engine)

print(df.head())

import pandas as pd
from sqlalchemy import create_engine

# Load CSV
df = pd.read_csv(r"C:\Users\YourName\Downloads\ecommerce_customer_segmentation_cleaned_dataset.csv")

# Connect MySQL
engine = create_engine("mysql+pymysql://root:your_password@localhost/your_database")

# Insert into table
df.to_sql("ecommerce_customer_segmentation", con=engine, if_exists="replace", index=False)

print("Data uploaded successfully!")

print(df.describe())
print(df.isnull().sum())