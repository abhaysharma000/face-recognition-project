import tkinter as tk
from tkinter import messagebox
import capture
import train
import attendance

def run_capture():
    name = name_entry.get()

    if name.strip() == "":
        messagebox.showwarning("Input Error", "Please enter a name first!")
        return

    try:
        capture.capture_faces(name)
        messagebox.showinfo("Success", f"Face dataset captured for {name}")
    except Exception as e:
        messagebox.showerror("Error", str(e))

def run_training():
    try:
        train.train_model()
        messagebox.showinfo("Success", "Model trained successfully!")
    except Exception as e:
        messagebox.showerror("Error", str(e))

def run_attendance():
    try:
        attendance.main()
    except Exception as e:
        messagebox.showerror("Error", str(e))

# ---------- GUI DESIGN ----------
root = tk.Tk()
root.title("Face Detection Attendance System")
root.geometry("450x350")

title_label = tk.Label(
    root,
    text="FACE DETECTION ATTENDANCE SYSTEM",
    font=("Arial", 14, "bold")
)
title_label.pack(pady=15)

#  NAME INPUT FIELD
name_label = tk.Label(root, text="Enter Student Name:", font=("Arial", 11))
name_label.pack(pady=5)

name_entry = tk.Entry(root, font=("Arial", 11), width=25)
name_entry.pack(pady=5)

btn_capture = tk.Button(
    root,
    text="1. Capture Face Dataset",
    font=("Arial", 12),
    width=30,
    command=run_capture
)
btn_capture.pack(pady=10)

btn_train = tk.Button(
    root,
    text="2. Train / Update Model",
    font=("Arial", 12),
    width=30,
    command=run_training
)
btn_train.pack(pady=10)

btn_attendance = tk.Button(
    root,
    text="3. Start Attendance",
    font=("Arial", 12),
    width=30,
    command=run_attendance
)
btn_attendance.pack(pady=10)

root.mainloop()
