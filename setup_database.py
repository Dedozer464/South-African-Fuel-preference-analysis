#!/usr/bin/env python3
"""
Database setup script for South African Fuel Preference Analysis
Creates SQLite database from schema and loads seed data
"""

import sqlite3
import csv
import os
from pathlib import Path

def setup_database(db_path='sa_fuel.db'):
    """Initialize database from schema and load seed data"""
    
    # Remove existing database if it exists
    if os.path.exists(db_path):
        print(f"Removing existing database: {db_path}")
        os.remove(db_path)
    
    # Connect to database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Read and execute schema
    schema_path = Path(__file__).parent / 'schema.sql'
    with open(schema_path, 'r') as f:
        schema = f.read()
    
    cursor.executescript(schema)
    print("✓ Database schema created")
    
    # Load seed data
    data_dir = Path(__file__).parent / 'data'
    
    if data_dir.exists():
        # Load ses_profiles
        ses_file = data_dir / 'ses_profiles.csv'
        if ses_file.exists():
            with open(ses_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cursor.execute(
                        'INSERT INTO ses_profiles (ses_id, ses_class, ses_rank, income_band_min, income_band_max, description) '
                        'VALUES (?, ?, ?, ?, ?, ?)',
                        (row['ses_id'], row['ses_class'], row['ses_rank'], row['income_band_min'], row['income_band_max'], row['description'])
                    )
            print(f"✓ Loaded {sum(1 for _ in open(ses_file)) - 1} SES profiles")
        
        # Load persons
        persons_file = data_dir / 'persons.csv'
        if persons_file.exists():
            with open(persons_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cursor.execute(
                        'INSERT INTO persons (person_id, full_name, age, gender, province, occupation, monthly_income, ses_id) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                        (row['person_id'], row['full_name'], row['age'], row['gender'], row['province'], row['occupation'], row['monthly_income'], row['ses_id'])
                    )
            print(f"✓ Loaded {sum(1 for _ in open(persons_file)) - 1} persons")
        
        # Load vehicles
        vehicles_file = data_dir / 'vehicles.csv'
        if vehicles_file.exists():
            with open(vehicles_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cursor.execute(
                        'INSERT INTO vehicles (vehicle_id, person_id, make, model, segment, car_age_years, engine_size_cc, transmission) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                        (row['vehicle_id'], row['person_id'], row['make'], row['model'], row['segment'], row['car_age_years'], row['engine_size_cc'], row['transmission'])
                    )
            print(f"✓ Loaded {sum(1 for _ in open(vehicles_file)) - 1} vehicles")
        
        # Load fuel_records
        fuel_records_file = data_dir / 'fuel_records.csv'
        if fuel_records_file.exists():
            with open(fuel_records_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cursor.execute(
                        'INSERT INTO fuel_records (record_id, person_id, fuel_type, avg_monthly_spend_zar, km_per_month, drive_type, fuel_burden_pct) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?)',
                        (row['record_id'], row['person_id'], row['fuel_type'], row['avg_monthly_spend_zar'], row['km_per_month'], row['drive_type'], row['fuel_burden_pct'])
                    )
            print(f"✓ Loaded {sum(1 for _ in open(fuel_records_file)) - 1} fuel records")
        
        # Load fuel_prices
        fuel_prices_file = data_dir / 'fuel_prices.csv'
        if fuel_prices_file.exists():
            with open(fuel_prices_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cursor.execute(
                        'INSERT INTO fuel_prices (price_id, fuel_type, province, price_per_litre, effective_date) '
                        'VALUES (?, ?, ?, ?, ?)',
                        (row['price_id'], row['fuel_type'], row['province'], row['price_per_litre'], row['effective_date'])
                    )
            print(f"✓ Loaded {sum(1 for _ in open(fuel_prices_file)) - 1} fuel prices")
    
    # Commit and close
    conn.commit()
    conn.close()
    
    print(f"\n✓ Database setup complete: {db_path}")
    return db_path

if __name__ == '__main__':
    setup_database()