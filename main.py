import tkinter as tk
from app import ColorTrackerApp

if __name__ == "__main__":
    root = tk.Tk()
    root.configure(bg='#f0f0f0')
    app = ColorTrackerApp(root)
    root.mainloop()