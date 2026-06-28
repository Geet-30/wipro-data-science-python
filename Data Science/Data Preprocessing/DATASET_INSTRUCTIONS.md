# Dataset Instructions

## Download Melbourne Housing Dataset

The actual dataset needs to be downloaded from Kaggle.

### Option 1: Download from Kaggle (Recommended)

1. Visit: https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot
2. Click "Download" button
3. Extract the `melb_data.csv` file
4. Place it in this directory: `Data Science/Data Preprocessing/`

### Option 2: Use Kaggle API

```bash
# Install Kaggle API
pip install kaggle

# Download dataset
kaggle datasets download -d dansbecker/melbourne-housing-snapshot

# Unzip
unzip melbourne-housing-snapshot.zip -d "Data Science/Data Preprocessing/"
```

### Option 3: Run Script Without Dataset

The preprocessing script will detect if the file is missing and provide instructions.

## Dataset Information

**Name:** Melbourne Housing Snapshot  
**Source:** Kaggle  
**Size:** ~13,580 rows, 21 columns  
**File:** melb_data.csv

**Columns Include:**
- Suburb - Suburb name
- Address - Property address
- Rooms - Number of rooms
- Type - Property type (h=house, u=unit, t=townhouse)
- Price - Price in Australian dollars (TARGET VARIABLE)
- Method - Sale method
- SellerG - Real estate agent
- Date - Date sold
- Distance - Distance from CBD
- Postcode - Postal code
- Bedroom2 - Number of bedrooms
- Bathroom - Number of bathrooms
- Car - Number of car spaces
- Landsize - Land size in square meters
- BuildingArea - Building size in square meters
- YearBuilt - Year property was built
- CouncilArea - Governing council for the area
- Lattitude - Latitude
- Longtitude - Longitude
- Regionname - General region
- Propertycount - Number of properties in suburb

## Expected Data Issues

The preprocessing script handles:
- ✅ Missing values in BuildingArea, YearBuilt, Car
- ✅ Missing CouncilArea data
- ✅ Outliers in Bedroom2, Rooms
- ✅ High cardinality in Suburb, Address
- ✅ Categorical encoding needed
- ✅ Date parsing

## After Download

Once you have `melb_data.csv` in this directory, run:

```bash
python house_price_preprocessing.py
```

The script will automatically:
1. Load the data
2. Clean inappropriate values
3. Handle missing data
4. Encode categorical variables
5. Generate visualizations
6. Save preprocessed data
7. Create comprehensive report
