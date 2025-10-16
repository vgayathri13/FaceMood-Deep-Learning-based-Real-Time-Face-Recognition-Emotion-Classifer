"""
Script to download and prepare FER2013 dataset from Kaggle
"""
import os
import sys
import subprocess

def setup_kaggle_credentials():
    """Check and setup Kaggle credentials"""
    kaggle_dir = os.path.expanduser('~/.kaggle')
    kaggle_json = os.path.join(kaggle_dir, 'kaggle.json')

    if not os.path.exists(kaggle_json):
        print("Kaggle credentials not found!")
        print("\nTo download FER2013 dataset, you need to:")
        print("1. Go to https://www.kaggle.com and sign in")
        print("2. Go to Account Settings: https://www.kaggle.com/settings")
        print("3. Scroll to 'API' section and click 'Create New API Token'")
        print("4. This downloads kaggle.json file")
        print("5. Run the following commands:")
        print(f"   mkdir -p {kaggle_dir}")
        print(f"   mv ~/Downloads/kaggle.json {kaggle_dir}/")
        print(f"   chmod 600 {kaggle_json}")
        print("\n6. Then run this script again")
        return False

    # Set proper permissions
    os.chmod(kaggle_json, 0o600)
    print("Kaggle credentials found!")
    return True

def download_fer2013():
    """Download FER2013 dataset from Kaggle"""
    print("\nDownloading FER2013 dataset from Kaggle...")

    # Create data directory
    data_dir = os.path.join(os.path.dirname(__file__), 'data', 'emotions')
    os.makedirs(data_dir, exist_ok=True)

    try:
        # Download dataset using kaggle API
        print("This will download approximately 300MB of data...")
        subprocess.run([
            'kaggle', 'datasets', 'download', '-d', 'msambare/fer2013',
            '-p', data_dir, '--unzip'
        ], check=True)

        print("\nDataset downloaded successfully!")

        # Find the CSV file
        csv_files = []
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if file.endswith('.csv'):
                    csv_files.append(os.path.join(root, file))

        if csv_files:
            print(f"\nFound dataset files:")
            for csv_file in csv_files:
                print(f"  - {csv_file}")
            print(f"\nYou can now train the model using:")
            print(f"python facemood_app.py train --data-path {csv_files[0]}")

        return True

    except subprocess.CalledProcessError as e:
        print(f"\nError downloading dataset: {e}")
        print("\nAlternative: Download manually from:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        print(f"And extract to: {data_dir}")
        return False

def main():
    """Main function"""
    print("=== FER2013 Dataset Downloader ===\n")

    if not setup_kaggle_credentials():
        sys.exit(1)

    download_fer2013()

if __name__ == "__main__":
    main()
