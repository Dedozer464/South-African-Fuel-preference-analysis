-- South African Fuel Preference Analysis Database Schema
-- SQLite format

-- Socio-Economic Status profiles reference table
CREATE TABLE ses_profiles (
    ses_id          INTEGER PRIMARY KEY,
    ses_class       TEXT NOT NULL,
    ses_rank        INTEGER NOT NULL,  -- 1=Lower, 2=Working, 3=Middle, 4=Upper
    income_band_min INTEGER,
    income_band_max INTEGER,
    description     TEXT
);

-- Person/respondent information
CREATE TABLE persons (
    person_id       INTEGER PRIMARY KEY,
    full_name       TEXT NOT NULL,
    age             INTEGER,
    gender          TEXT,
    province        TEXT,
    occupation      TEXT,
    monthly_income  REAL NOT NULL,
    ses_id          INTEGER REFERENCES ses_profiles(ses_id)
);

-- Vehicle ownership details
CREATE TABLE vehicles (
    vehicle_id      INTEGER PRIMARY KEY,
    person_id       INTEGER REFERENCES persons(person_id),
    make            TEXT NOT NULL,
    model           TEXT NOT NULL,
    segment         TEXT,
    car_age_years   INTEGER,
    engine_size_cc  INTEGER,
    transmission    TEXT
);

-- Fuel consumption and spending records
CREATE TABLE fuel_records (
    record_id               INTEGER PRIMARY KEY,
    person_id               INTEGER REFERENCES persons(person_id),
    fuel_type               TEXT NOT NULL CHECK(fuel_type IN ('Petrol','Diesel')),
    avg_monthly_spend_zar   REAL,
    km_per_month            INTEGER,
    drive_type              TEXT,  -- City / Highway / Rural / Mixed
    cost_per_km             REAL GENERATED ALWAYS AS
                              (ROUND(avg_monthly_spend_zar / km_per_month, 2)) STORED,
    fuel_burden_pct         REAL   -- % of income spent on fuel (populated via INSERT)
);

-- Fuel pricing by province and date
CREATE TABLE fuel_prices (
    price_id        INTEGER PRIMARY KEY,
    fuel_type       TEXT NOT NULL,
    province        TEXT,
    price_per_litre REAL,
    effective_date  TEXT
);

-- Create indexes for common queries
CREATE INDEX idx_persons_province ON persons(province);
CREATE INDEX idx_persons_ses_id ON persons(ses_id);
CREATE INDEX idx_vehicles_person_id ON vehicles(person_id);
CREATE INDEX idx_fuel_records_person_id ON fuel_records(person_id);
CREATE INDEX idx_fuel_prices_province_date ON fuel_prices(province, effective_date);
