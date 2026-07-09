import json

FILE_NAME = "patients.json"

def load_data():
    try:
        with open(FILE_NAME, "r") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"last_id": 0, "patients": []}

def save_data(data):
    with open(FILE_NAME, "w") as file:
        json.dump(data, file, indent=4)

def delete_patient(db_data, delete_id):
    db_data["patients"] = [p for p in db_data["patients"] if p["id"] != delete_id]
    save_data(db_data)
    return db_data