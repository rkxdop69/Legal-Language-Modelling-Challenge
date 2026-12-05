import os, zipfile

zip_filename = 'CS781-CP-Rajat-Kumar-230839-report_code.zip'
if os.path.exists(zip_filename):
    os.remove(zip_filename)

print(f"Creating {zip_filename}...")
with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
    # 1. Add report/CS781-CP-Rajat-Kumar-230839-report.pdf
    pdf_path = os.path.join('report', 'CS781-CP-Rajat-Kumar-230839-report.pdf')
    zipf.write(pdf_path, arcname=f"report/CS781-CP-Rajat-Kumar-230839-report.pdf")
    
    # 2. Add code/ folders
    for root, dirs, files in os.walk('code'):
        for f in files:
            # Exclude any weights, cache, or temporary files
            if f.endswith(('.pt', '.bin', '.safetensors', '.ckpt', '.pyc', '.zip')):
                continue
            if '__pycache__' in root:
                continue
            full_path = os.path.join(root, f)
            arcname = os.path.relpath(full_path, '.')
            # Normalize to forward slash for standard zip
            arcname = arcname.replace('\\', '/')
            zipf.write(full_path, arcname=arcname)

print("ZIP archive created successfully!")
print(f"Archive size: {os.path.getsize(zip_filename):,} bytes")

# Verify contents
with zipfile.ZipFile(zip_filename, 'r') as zipf:
    namelist = zipf.namelist()
    print(f"Total files in archive: {len(namelist)}")
    print("Files in archive:")
    for name in sorted(namelist):
        print(f"  {name}")
