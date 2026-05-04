# ===================== Advanced Data Analyzer Pro (with Telegram) =====================
import customtkinter as ctk
from tkinter import filedialog, messagebox, Toplevel, simpledialog, BooleanVar
import pandas as pd
import numpy as np
import os, json, pickle, threading, io, re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Visualization
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ML & Stats
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from scipy import stats
    ADVANCED_STATS_AVAILABLE = True
except ImportError:
    ADVANCED_STATS_AVAILABLE = False

try:
    from spellchecker import SpellChecker
    SPELLCHECKER_AVAILABLE = True
except ImportError:
    SPELLCHECKER_AVAILABLE = False

# Image processing
import cv2
from PIL import Image

try:
    from paddleocr import PaddleOCR
    PADDOCR_AVAILABLE = True
except ImportError:
    PADDOCR_AVAILABLE = False

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    from img2table.document import Image as Img2TableImage
    from img2table.ocr import PaddleOCR as Img2TablePaddleOCR
    from img2table.ocr import EasyOCR as Img2TableEasyOCR
    IMG2TABLE_AVAILABLE = True
except ImportError:
    IMG2TABLE_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    import urllib.request
    from urllib.parse import urlparse
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# -------------------- App Config --------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class LoginWindow(ctk.CTk):
    """Login screen before the main application"""
    def __init__(self, master_app):
        super().__init__()
        self.master_app = master_app
        self.title("تسجيل الدخول")
        self.geometry("420x320")
        self.resizable(False, False)
        self.eval('tk::PlaceWindow . center')

        ctk.CTkLabel(self, text="محلل البيانات الاحترافي", font=ctk.CTkFont(size=20, weight="bold")).pack(pady=25)
        ctk.CTkLabel(self, text="أدخل الرقم السري للمتابعة:").pack(pady=(10,0))
        self.pwd_entry = ctk.CTkEntry(self, show="*", width=220, font=ctk.CTkFont(size=14))
        self.pwd_entry.pack(pady=12)
        self.pwd_entry.bind("<Return>", lambda e: self.check_password())

        self.msg_label = ctk.CTkLabel(self, text="", text_color="red")
        self.msg_label.pack()

        ctk.CTkButton(self, text="دخول", width=100, command=self.check_password).pack(pady=10)

        ctk.CTkLabel(self, text="Islam ElSaid Najm", font=ctk.CTkFont(size=13, slant="italic")).pack(side="bottom", pady=15)

    def check_password(self):
        if self.pwd_entry.get() == "2007":
            self.destroy()
            self.master_app.launch_main_app()
        else:
            self.msg_label.configure(text="❌ رقم سري خاطئ!")


class DataAnalyzerApp:
    """Main application class"""
    def __init__(self):
        # Temporary root to host the login window
        self.temp_root = ctk.CTk()
        self.temp_root.withdraw()
        self.login = LoginWindow(self)
        self.temp_root.mainloop()

    def launch_main_app(self):
        self.temp_root.destroy()
        self.root = ctk.CTk()
        self.root.title("محلل البيانات الاحترافي - مع تيليجرام")
        self.root.geometry("1400x850")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Core data
        self.current_df = None
        self.original_df = None
        self.current_file_name = ""
        self.history_file = "history.json"
        self.history = self.load_history()
        self.session_file = "session.pkl"

        # OCR objects
        self.paddle_ocr = None
        self.easy_ocr_reader = None
        self.img2table_paddle_ocr = None
        self.img2table_easy_ocr = None

        # Telegram settings
        self.telegram_config = self.load_telegram_config()
        self.auto_send_var = BooleanVar(value=False)

        # UI elements
        self.progress_bar = None
        self.current_theme = "dark"

        self.init_ocr_engines()
        self.setup_ui()
        self.update_history_display()
        self.restore_session()
        self.bind_shortcuts()

    # ==================== Window management ====================
    def on_close(self):
        self.save_session()
        self.root.destroy()

    def bind_shortcuts(self):
        self.root.bind("<Control-o>", lambda e: self.load_excel())
        self.root.bind("<Control-i>", lambda e: self.load_image())
        self.root.bind("<Control-s>", lambda e: self.save_result())
        self.root.bind("<Control-q>", lambda e: self.root.destroy())
        self.root.bind("<Control-l>", lambda e: self.toggle_theme())
        self.root.bind("<Control-p>", lambda e: self.plot_graph())

    # ==================== Session & history ====================
    def save_session(self):
        if self.current_df is not None:
            session = {"df": self.current_df, "file_name": self.current_file_name}
            with open(self.session_file, 'wb') as f:
                pickle.dump(session, f)

    def restore_session(self):
        if os.path.exists(self.session_file):
            try:
                with open(self.session_file, 'rb') as f:
                    session = pickle.load(f)
                self.current_df = session["df"]
                self.current_file_name = session["file_name"]
                self.file_label.configure(text=f"📄 {self.current_file_name}")
                self.display_dataframe()
            except Exception as e:
                print("Session restore failed:", e)

    def load_history(self):
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []

    def save_history_to_file(self):
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=4, ensure_ascii=False)

    def add_to_history(self, path):
        self.history.insert(0, {
            "file": path,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "original_name": self.current_file_name
        })
        self.history = self.history[:50]
        self.save_history_to_file()
        self.update_history_display()

    def update_history_display(self):
        for widget in self.history_listbox.winfo_children():
            widget.destroy()
        for record in self.history:
            frame = ctk.CTkFrame(self.history_listbox)
            frame.pack(fill="x", pady=2)
            ctk.CTkLabel(frame, text=os.path.basename(record['file']), anchor="w").pack(side="left", fill="x", expand=True)
            ctk.CTkButton(frame, text="فتح", width=50, command=lambda p=record['file']: self.open_saved_file(p)).pack(side="right")

    def open_saved_file(self, path):
        if os.path.exists(path):
            try:
                if path.endswith(('.xlsx','.xls')):
                    self.current_df = pd.read_excel(path)
                elif path.endswith('.csv'):
                    self.current_df = pd.read_csv(path)
                self.current_file_name = os.path.basename(path)
                self.file_label.configure(text=f"📄 {self.current_file_name}")
                self.display_dataframe()
            except Exception as e:
                messagebox.showerror("خطأ", str(e))
        else:
            messagebox.showerror("خطأ", "الملف غير موجود")

    # ==================== OCR initialization ====================
    def init_ocr_engines(self):
        if PADDOCR_AVAILABLE:
            try:
                self.paddle_ocr = PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)
                self.img2table_paddle_ocr = Img2TablePaddleOCR(lang='ch')
                print("PaddleOCR initialized.")
            except Exception as e:
                print(f"PaddleOCR failed: {e}")
        if EASYOCR_AVAILABLE:
            try:
                self.easy_ocr_reader = easyocr.Reader(['ch_sim','en'], gpu=False, verbose=False)
                self.img2table_easy_ocr = Img2TableEasyOCR(lang=['ch_sim','en'])
                print("EasyOCR initialized.")
            except Exception as e:
                print(f"EasyOCR failed: {e}")

    def preprocess_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None: return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5,5), 0)
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        kernel = np.ones((3,3), np.uint8)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            x,y,w,h = cv2.boundingRect(max_contour)
            if w*h > 0.3*img.shape[0]*img.shape[1]:
                return closed[y:y+h, x:x+w]
        return closed

    def extract_table_with_img2table(self, image_path):
        if not IMG2TABLE_AVAILABLE: return None
        ocr = self.img2table_paddle_ocr or self.img2table_easy_ocr
        if ocr is None: return None
        try:
            img = Img2TableImage(src=image_path, detect_rotation=True)
            tables = img.extract_tables(ocr=ocr, implicit_rows=True, borderless_tables=True)
            return tables[0].df if tables else None
        except Exception as e:
            print("img2table error:", e)
            return None

    def extract_text_with_ocr(self, image_path):
        preprocessed = self.preprocess_image(image_path)
        if preprocessed is None: return None
        pil_img = Image.fromarray(preprocessed)
        temp_path = "temp_preprocessed.png"
        pil_img.save(temp_path)

        ocr_result = None
        if self.paddle_ocr:
            try:
                result = self.paddle_ocr.ocr(temp_path, cls=True)
                if result and result[0]: ocr_result = result
            except Exception as e: print("PaddleOCR error:", e)

        if ocr_result is None and self.easy_ocr_reader:
            try:
                result = self.easy_ocr_reader.readtext(temp_path, detail=1, paragraph=False)
                if result:
                    ocr_result = []
                    for bbox, text, conf in result:
                        paddle_box = [[[int(bbox[0][0]),int(bbox[0][1])],[int(bbox[1][0]),int(bbox[1][1])],
                                       [int(bbox[2][0]),int(bbox[2][1])],[int(bbox[3][0]),int(bbox[3][1])]]]
                        ocr_result.append([paddle_box, (text, conf)])
                    ocr_result = [ocr_result]
            except Exception as e: print("EasyOCR error:", e)

        if os.path.exists(temp_path): os.remove(temp_path)
        if not ocr_result: return None
        return self.reconstruct_dataframe_from_ocr(ocr_result)

    def reconstruct_dataframe_from_ocr(self, ocr_result):
        blocks = []
        for line in ocr_result[0]:
            bbox, (text, conf) = line
            x = sum([p[0] for p in bbox])/4
            y = sum([p[1] for p in bbox])/4
            blocks.append({'text':text, 'x':x, 'y':y, 'bbox':bbox, 'conf':conf})
        if not blocks: return None
        blocks.sort(key=lambda b: b['y'])
        y_coords = [b['y'] for b in blocks]
        y_diffs = np.diff(y_coords)
        threshold = np.percentile(y_diffs, 75) if len(y_diffs)>0 else 10

        rows = []
        cur_row = [blocks[0]]
        cur_y = blocks[0]['y']
        for b in blocks[1:]:
            if abs(b['y'] - cur_y) > threshold:
                rows.append(sorted(cur_row, key=lambda x: x['x']))
                cur_row = [b]
                cur_y = b['y']
            else:
                cur_row.append(b)
        if cur_row: rows.append(sorted(cur_row, key=lambda x: x['x']))

        max_cols = max(len(r) for r in rows)
        data = []
        for r in rows:
            data.append([r[i]['text'] if i<len(r) else "" for i in range(max_cols)])
        cols = [f"col_{i+1}" for i in range(max_cols)]
        if data and all(isinstance(c,str) and not c.isdigit() for c in data[0]):
            cols = data[0]
            data = data[1:]
        return pd.DataFrame(data, columns=cols)

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff")])
        if not path: return
        self.show_loading(True)
        threading.Thread(target=self._image_worker, args=(path,), daemon=True).start()

    def _image_worker(self, path):
        df = self.extract_table_with_img2table(path) or self.extract_text_with_ocr(path)
        self.root.after(0, self._image_done, df, path)

    def _image_done(self, df, path):
        self.show_loading(False)
        if df is not None:
            self.current_df = df
            self.current_file_name = os.path.basename(path)
            self.file_label.configure(text=f"🖼️ {self.current_file_name}")
            self.display_dataframe()
            self.auto_send_if_enabled("تم استخراج الجدول من الصورة بنجاح")
        else:
            messagebox.showerror("خطأ", "تعذر استخراج جدول من الصورة")

    # ==================== UI setup ====================
    def setup_ui(self):
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self.root, width=250)
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.sidebar.grid_propagate(False)

        ctk.CTkLabel(self.sidebar, text="📂 السجل", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        self.history_listbox = ctk.CTkScrollableFrame(self.sidebar, height=400)
        self.history_listbox.pack(fill="both", expand=True, padx=5, pady=5)
        ctk.CTkButton(self.sidebar, text="مسح السجل", command=self.clear_history).pack(pady=5)

        # Main area
        self.main_frame = ctk.CTkFrame(self.root)
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(2, weight=1)

        # Toolbar
        toolbar = ctk.CTkFrame(self.main_frame)
        toolbar.grid(row=0, column=0, sticky="ew", pady=5)

        buttons = [
            ("📂 ملف", self.load_excel),
            ("🖼️ صورة", self.load_image),
            ("📄 PDF", self.load_pdf),
            ("🌐 URL", self.load_url),
            ("🗃️ SQLite", self.load_sqlite),
            ("📚 دفعة صور", self.batch_images),
            ("🧹 تنظيف", self.auto_clean),
            ("📊 تحليل", self.analyze_data),
            ("📈 متقدم", self.show_advanced_window),
            ("📉 رسم", self.plot_graph),
            ("💾 حفظ", self.save_result),
            ("💾 جلسة", self.save_session),
            ("🌓 سمة", self.toggle_theme),
        ]
        for text, cmd in buttons:
            ctk.CTkButton(toolbar, text=text, command=cmd, width=80).pack(side="left", padx=2)

        # Telegram row
        telegram_frame = ctk.CTkFrame(self.main_frame)
        telegram_frame.grid(row=1, column=0, sticky="ew", pady=2)
        ctk.CTkButton(telegram_frame, text="⚙️ إعداد تيليجرام", width=120, command=self.configure_telegram).pack(side="left", padx=5)
        ctk.CTkCheckBox(telegram_frame, text="إرسال تلقائي", variable=self.auto_send_var).pack(side="left", padx=10)
        ctk.CTkButton(telegram_frame, text="📤 أرسل التحليل", width=120, command=self.manual_send_to_telegram).pack(side="left", padx=5)

        self.progress_bar = ctk.CTkProgressBar(self.main_frame, mode='indeterminate')
        self.progress_bar.grid(row=2, column=0, sticky="ew", pady=2)
        self.progress_bar.grid_remove()

        self.file_label = ctk.CTkLabel(self.main_frame, text="لا توجد بيانات", font=ctk.CTkFont(size=14))
        self.file_label.grid(row=3, column=0, sticky="w")

        self.table_frame = ctk.CTkScrollableFrame(self.main_frame, height=300)
        self.table_frame.grid(row=4, column=0, sticky="nsew", pady=5)

        self.analysis_text = ctk.CTkTextbox(self.main_frame, height=150)
        self.analysis_text.grid(row=5, column=0, sticky="ew", pady=5)

    def show_loading(self, show):
        if show:
            self.progress_bar.grid()
            self.progress_bar.start()
        else:
            self.progress_bar.stop()
            self.progress_bar.grid_remove()

    def toggle_theme(self):
        if self.current_theme == "dark":
            ctk.set_appearance_mode("light")
            self.current_theme = "light"
        else:
            ctk.set_appearance_mode("dark")
            self.current_theme = "dark"

    # ==================== Data loading ====================
    def load_excel(self):
        path = filedialog.askopenfilename(filetypes=[("Excel/CSV", "*.xlsx *.xls *.csv")])
        if not path: return
        try:
            if path.endswith(('.xlsx','.xls')):
                xls = pd.ExcelFile(path)
                if len(xls.sheet_names) > 1:
                    sheet = simpledialog.askstring("اختيار الورقة", f"الأوراق: {xls.sheet_names}")
                    df = pd.read_excel(path, sheet_name=sheet) if sheet else pd.read_excel(path)
                else:
                    df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
            self.set_data(df, os.path.basename(path))
        except Exception as e:
            messagebox.showerror("خطأ", str(e))

    def load_pdf(self):
        if not PDFPLUMBER_AVAILABLE:
            messagebox.showerror("خطأ", "تثبيت pdfplumber مطلوب")
            return
        path = filedialog.askopenfilename(filetypes=[("PDF", "*.pdf")])
        if not path: return
        try:
            tables = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    t = page.extract_table()
                    if t: tables.append(pd.DataFrame(t[1:], columns=t[0]))
            if tables:
                self.set_data(pd.concat(tables, ignore_index=True), os.path.basename(path))
            else:
                messagebox.showinfo("معلومة", "لا جداول")
        except Exception as e:
            messagebox.showerror("خطأ", str(e))

    def load_url(self):
        if not BS4_AVAILABLE:
            messagebox.showerror("خطأ", "تثبيت BeautifulSoup مطلوب")
            return
        url = simpledialog.askstring("رابط", "أدخل رابط يحتوي على جدول HTML:")
        if not url: return
        try:
            with urllib.request.urlopen(url) as resp:
                soup = BeautifulSoup(resp.read(), 'html.parser')
            table = soup.find('table')
            if table:
                df = pd.read_html(str(table))[0]
                self.set_data(df, url)
            else:
                messagebox.showinfo("معلومة", "لا جدول")
        except Exception as e:
            messagebox.showerror("خطأ", str(e))

    def load_sqlite(self):
        path = filedialog.askopenfilename(filetypes=[("SQLite", "*.db *.sqlite")])
        if not path: return
        try:
            conn = sqlite3.connect(path)
            tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)
            if tables.empty:
                messagebox.showinfo("معلومة", "لا جداول في قاعدة البيانات")
                return
            name = simpledialog.askstring("جدول", f"اختر من: {tables['name'].tolist()}")
            if name:
                df = pd.read_sql_query(f"SELECT * FROM {name}", conn)
                self.set_data(df, os.path.basename(path))
            conn.close()
        except Exception as e:
            messagebox.showerror("خطأ", str(e))

    def batch_images(self):
        files = filedialog.askopenfilenames(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
        if not files: return
        dfs = []
        for f in files:
            df = self.extract_table_with_img2table(f) or self.extract_text_with_ocr(f)
            if df is not None: dfs.append(df)
        if dfs:
            self.set_data(pd.concat(dfs, ignore_index=True), f"{len(files)} صورة")
        else:
            messagebox.showinfo("معلومة", "لا جداول مستخرجة")

    def set_data(self, df, name):
        self.current_df = df
        self.original_df = df.copy()
        self.current_file_name = name
        self.file_label.configure(text=f"📄 {name}")
        self.display_dataframe()
        self.analysis_text.delete("1.0", "end")
        self.analysis_text.insert("1.0", f"تم تحميل {name} بنجاح.")

    def display_dataframe(self):
        for widget in self.table_frame.winfo_children():
            widget.destroy()
        if self.current_df is None: return
        cols = self.current_df.columns.tolist()
        for c, col in enumerate(cols):
            ctk.CTkLabel(self.table_frame, text=str(col), font=ctk.CTkFont(weight="bold"), width=100).grid(row=0, column=c, padx=1, pady=1)
        for i in range(min(100, len(self.current_df))):
            for j, col in enumerate(cols):
                ctk.CTkLabel(self.table_frame, text=str(self.current_df.iloc[i, j])[:30], width=100).grid(row=i+1, column=j, padx=1, pady=1, sticky="w")

    # ==================== Data cleaning ====================
    def auto_clean(self):
        if self.current_df is None: return
        self.show_loading(True)
        df = self.current_df.copy()
        df = df.drop_duplicates()
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors='ignore')
                try:
                    df[col] = pd.to_datetime(df[col], errors='ignore')
                except:
                    pass
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    mode = df[col].mode()
                    df[col].fillna(mode[0] if not mode.empty else "N/A", inplace=True)
        self.current_df = df
        self.display_dataframe()
        self.show_loading(False)
        self.analysis_text.delete("1.0","end")
        self.analysis_text.insert("1.0","تم تنظيف البيانات تلقائياً: إزالة التكرارات، تحويل الأنواع، معالجة القيم المفقودة.")
        self.auto_send_if_enabled(self.analysis_text.get("1.0","end-1c"))

    # ==================== Analysis ====================
    def analyze_data(self):
        if self.current_df is None:
            messagebox.showwarning("تحذير", "لا توجد بيانات")
            return
        analysis = []
        analysis.append(f"📊 تحليل: {self.current_file_name}")
        analysis.append(f"الأبعاد: {self.current_df.shape[0]} صف × {self.current_df.shape[1]} عمود")
        numeric = self.current_df.select_dtypes(include=[np.number])
        if not numeric.empty:
            analysis.append("\nإحصائيات الأعمدة الرقمية:\n" + numeric.describe().to_string())
        self.analysis_text.delete("1.0","end")
        self.analysis_text.insert("1.0", "\n".join(analysis))
        self.auto_send_if_enabled(self.analysis_text.get("1.0","end-1c"))

    # ==================== Plotting ====================
    def plot_graph(self):
        if self.current_df is None: return
        numeric = self.current_df.select_dtypes(include=[np.number]).columns.tolist()
        all_cols = self.current_df.columns.tolist()
        win = Toplevel(self.root)
        win.title("رسوم بيانية")
        ctk.CTkLabel(win, text="نوع الرسم:").pack()
        ptype = ctk.CTkComboBox(win, values=["scatter","line","bar","hist","box","pie"])
        ptype.pack()
        ctk.CTkLabel(win, text="X:").pack()
        x = ctk.CTkComboBox(win, values=all_cols)
        x.pack()
        ctk.CTkLabel(win, text="Y (اختياري):").pack()
        y = ctk.CTkComboBox(win, values=[""]+numeric)
        y.pack()
        ctk.CTkButton(win, text="رسم", command=lambda: self.draw_plot(win, ptype.get(), x.get(), y.get())).pack(pady=10)

    def draw_plot(self, win, ptype, xcol, ycol):
        fig, ax = plt.subplots()
        try:
            df = self.current_df
            if ptype == "scatter":
                if not ycol: return
                ax.scatter(df[xcol], df[ycol])
                ax.set(xlabel=xcol, ylabel=ycol)
            elif ptype == "line":
                if not ycol: return
                ax.plot(df[xcol], df[ycol])
                ax.set(xlabel=xcol, ylabel=ycol)
            elif ptype == "bar":
                if ycol:
                    ax.bar(df[xcol].astype(str), df[ycol])
                    ax.set(ylabel=ycol)
                else:
                    df[xcol].value_counts().plot.bar(ax=ax)
                ax.set(xlabel=xcol)
            elif ptype == "hist":
                df[xcol].hist(ax=ax, bins=20)
                ax.set(xlabel=xcol)
            elif ptype == "box":
                if ycol:
                    df.boxplot(column=ycol, by=xcol, ax=ax)
                else:
                    df.boxplot(column=xcol, ax=ax)
            elif ptype == "pie":
                df[xcol].value_counts().plot.pie(ax=ax, autopct='%1.1f%%')
                ax.set_ylabel('')
            plt.tight_layout()
        except Exception as e:
            messagebox.showerror("خطأ", str(e))
            return
        plot_win = Toplevel(self.root)
        canvas = FigureCanvasTkAgg(fig, plot_win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    # ==================== Telegram integration ====================
    def load_telegram_config(self):
        if os.path.exists("telegram_config.json"):
            with open("telegram_config.json", 'r') as f:
                return json.load(f)
        return {"bot_token": "", "chat_id": ""}

    def save_telegram_config(self, token, chat_id):
        cfg = {"bot_token": token, "chat_id": chat_id}
        with open("telegram_config.json", 'w') as f:
            json.dump(cfg, f)
        self.telegram_config = cfg

    def configure_telegram(self):
        token = simpledialog.askstring("Token", "أدخل Bot Token:")
        if token:
            chat = simpledialog.askstring("Chat ID", "أدخل Chat ID:")
            if chat:
                self.save_telegram_config(token, chat)
                messagebox.showinfo("تم", "تم حفظ إعدادات التليجرام")

    def send_text_to_telegram(self, text):
        if not REQUESTS_AVAILABLE:
            messagebox.showerror("خطأ", "لم يتم تثبيت requests")
            return False
        token = self.telegram_config.get("bot_token")
        chat_id = self.telegram_config.get("chat_id")
        if not token or not chat_id:
            messagebox.showwarning("تحذير", "يرجى إعداد التليجرام أولاً")
            return False
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        try:
            resp = requests.post(url, data={"chat_id": chat_id, "text": text[:4000]})
            return resp.ok
        except Exception as e:
            messagebox.showerror("فشل الإرسال", str(e))
            return False

    def auto_send_if_enabled(self, text):
        if self.auto_send_var.get():
            if self.send_text_to_telegram(text):
                self.analysis_text.insert("end", "\n✅ تم إرسال التحليل تلقائياً إلى تيليجرام")

    def manual_send_to_telegram(self):
        text = self.analysis_text.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showwarning("تحذير", "لا يوجد تحليل لإرساله")
            return
        if self.send_text_to_telegram(text):
            messagebox.showinfo("تم", "تم إرسال التحليل إلى تيليجرام")

    # ==================== Save results ====================
    def save_result(self):
        if self.current_df is None: return
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if not path: return
        with pd.ExcelWriter(path) as writer:
            self.current_df.to_excel(writer, sheet_name="البيانات", index=False)
        self.add_to_history(path)
        messagebox.showinfo("تم", f"تم الحفظ في {path}")

    def show_advanced_window(self):
        # Placeholder for advanced window (regression, clustering, etc.)
        messagebox.showinfo("قيد التطوير", "نافذة التحليل المتقدم قيد التطوير")

    def clear_history(self):
        self.history = []
        self.save_history_to_file()
        self.update_history_display()

if __name__ == "__main__":
    app = DataAnalyzerApp()
