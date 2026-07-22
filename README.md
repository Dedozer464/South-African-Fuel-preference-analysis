# South African Fuel Preference Analysis

## Database Setup

This project uses SQLite for storing fuel preference and vehicle data. Rather than committing binary database files to Git, the database is generated locally from version-controlled schema and seed data files.

### Quick Start

#### 1. Initialize the Database

```bash
python setup_database.py
```

This will:
- Create `sa_fuel.db` in the project root
- Load the schema from `schema.sql`
- Populate seed data from CSV files in the `data/` directory

#### 2. Database Structure

The database includes 5 tables:

- **ses_profiles** — Socio-economic status classifications (Lower, Working, Middle, Upper)
- **persons** — Respondent/participant information
- **vehicles** — Vehicle ownership records
- **fuel_records** — Monthly fuel consumption and spending data
- **fuel_prices** — Provincial fuel prices by date

### File Structure

```
├── schema.sql                    # Database schema (version controlled)
├── setup_database.py             # Setup script
├── data/
│   ├── ses_profiles.csv         # SES classification seed data
│   ├── persons.csv              # Respondent records
│   ├── vehicles.csv             # Vehicle ownership data
│   ├── fuel_records.csv         # Fuel consumption records
│   └── fuel_prices.csv          # Regional fuel pricing data
└── sa_fuel.db                   # Generated database (git ignored)
```

### Querying the Database

```python
import sqlite3

conn = sqlite3.connect('sa_fuel.db')
cursor = conn.cursor()

# Example: Get fuel spending by province
cursor.execute('''
    SELECT p.province, AVG(f.avg_monthly_spend_zar) as avg_spend
    FROM fuel_records f
    JOIN persons p ON f.person_id = p.person_id
    GROUP BY p.province
''')

for row in cursor.fetchall():
    print(row)

conn.close()
```

### Modifying Data

To update seed data:
1. Edit the corresponding CSV file in the `data/` directory
2. Run `python setup_database.py` to regenerate the database
3. Commit the CSV changes (but not the `.db` file)

### Database Relationships

```
ses_profiles (1) ──→ (many) persons
    ↓
  persons (1) ──→ (many) vehicles
    ↓           ──→ (many) fuel_records
```

### Notes

- The `cost_per_km` field in `fuel_records` is automatically calculated as `GENERATED ALWAYS AS STORED`
- Indexes are created on commonly queried fields for performance
- The database uses `CHECK` constraints to enforce valid fuel types (Petrol/Diesel)