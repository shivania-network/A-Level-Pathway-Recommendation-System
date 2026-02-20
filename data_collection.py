"""
Data Collection Module
Handles data upload, validation, and storage
"""

import pandas as pd
import os
from datetime import datetime
import json

class DataCollector:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.reports_dir = 'reports'
        self.upload_dir = 'uploads'
        
        # Create directories if they don't exist
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        os.makedirs(self.upload_dir, exist_ok=True)
    
    def validate_csv_structure(self, df):
        """
        Validate that the CSV has the correct structure
        """
        required_columns = ['student_id', 'recommended_track']
        
        # Check basic columns
        for col in required_columns:
            if col not in df.columns:
                return False, f"Missing required column: {col}"
        
        # Check for subject scores
        subjects = ['math', 'science', 'social_studies', 'english', 'kinyarwanda']
        found_columns = set()
        
        for prefix in ['s1_term_1', 's1_term_2', 's2_term_1', 's2_term_2', 's3_term_1', 's3_term_2']:
            for subject in subjects:
                col_name = f"{prefix}_{subject}"
                if col_name in df.columns:
                    found_columns.add(col_name)
        
        if len(found_columns) < 30:
            return False, f"Expected 30 subject score columns, found {len(found_columns)}"
        
        return True, "CSV structure is valid"
    
    def upload_and_validate(self, file_path):
        """
        Upload and validate CSV file
        """
        try:
            print(f"\n=== DATA UPLOAD AND VALIDATION ===")
            print(f"Processing file: {file_path}")
            
            # Read CSV
            df = pd.read_csv(file_path)
            print(f"✓ File loaded successfully")
            print(f"  - Rows: {len(df)}")
            print(f"  - Columns: {len(df.columns)}")
            
            # Validate structure
            is_valid, message = self.validate_csv_structure(df)
            if not is_valid:
                return False, message, None
            print(f"✓ {message}")
            
            # Check for missing values
            missing_count = df.isnull().sum().sum()
            if missing_count > 0:
                print(f"⚠ Warning: {missing_count} missing values found")
            
            # Check class distribution
            if 'recommended_track' in df.columns:
                print(f"✓ Class distribution:")
                for pathway, count in df['recommended_track'].value_counts().items():
                    print(f"  - {pathway}: {count} students")
            
            print(f"✓ Data validation complete!")
            return True, "Data successfully uploaded and validated", df
        
        except Exception as e:
            return False, f"Error processing file: {str(e)}", None
    
    def save_upload_metadata(self, filename, dataframe, status='success'):
        """
        Save metadata about the upload
        """
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'filename': filename,
            'rows': len(dataframe),
            'columns': list(dataframe.columns),
            'status': status,
            'summary': {
                'total_students': len(dataframe),
                'class_distribution': dataframe['recommended_track'].value_counts().to_dict() if 'recommended_track' in dataframe.columns else {},
                'missing_values': dataframe.isnull().sum().sum()
            }
        }
        
        metadata_file = os.path.join(self.reports_dir, f"upload_metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(metadata_file, 'w') as f:
           json.dump(metadata, f, indent=2, default=str)

        
        print(f"✓ Metadata saved to {metadata_file}")
        return metadata

def main():
    """Example usage"""
    collector = DataCollector()
    
    csv_file = 'data/s1_s2_s3_to_a_level_outcomes.csv'
    
    if os.path.exists(csv_file):
        success, message, df = collector.upload_and_validate(csv_file)
        
        if success:
            print(f"\n✓ {message}")
            collector.save_upload_metadata(csv_file, df)
        else:
            print(f"\n✗ {message}")
    else:
        print(f"CSV file not found at {csv_file}")

if __name__ == '__main__':
    main()