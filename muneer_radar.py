import re
import os
import time
import csv
import queue
import threading
import base64
import json
from datetime import datetime
from io import BytesIO

from dotenv import load_dotenv
load_dotenv()

from PIL import Image, ImageTk
import pygetwindow as gw
from groq import Groq
import customtkinter as ctk
import keyboard
import mss
import mss.tools
import pyautogui
import requests

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

import tkinter as tk
import ctypes
import ctypes.wintypes

# =====================================================================
# ⚙️ إعدادات الـ API - 3 مفاتيح Groq + احتياطي Gemini
# =====================================================================

_raw_groq_keys = [
    os.getenv("GROQ_API_KEY_1", ""),
    os.getenv("GROQ_API_KEY_2", ""),
    os.getenv("GROQ_API_KEY_3", ""),
]
GROQ_API_KEYS = [k for k in _raw_groq_keys if k]

GROQ_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "llama-3.1-8b-instant",
    "llama-3.2-90b-vision-preview",
    "llama-3.2-11b-vision-preview",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"

current_key_index   = 0
current_model_index = 0
client              = None
active_model_name   = GROQ_MODELS[0]
use_gemini_fallback = False

# ── تتبع الطوابير للشاشة الثانية (Thread-Safe) ──
ai_queue_items       = []
whatsapp_queue_items = []
queue_lock           = threading.Lock()
app_instance         = None

_COUNTER_FILE = os.path.join(os.path.expanduser("~"), "Desktop", "muneer_api_counter.json")

def _load_counters():
    defaults = {
        "groq_total": 0, "gemini_total": 0,
        "groq_success": 0, "groq_fail": 0,
        "gemini_success": 0, "gemini_fail": 0,
        "grand_total": 0,
    }
    try:
        if os.path.exists(_COUNTER_FILE):
            with open(_COUNTER_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
                defaults.update(saved)
    except Exception:
        pass
    return defaults

def _save_counters():
    try:
        with open(_COUNTER_FILE, "w", encoding="utf-8") as f:
            json.dump(api_call_counters, f)
    except Exception:
        pass

api_call_counters = _load_counters()
api_counter_lock  = threading.Lock()

def _inc(key, amount=1):
    with api_counter_lock:
        api_call_counters[key] = api_call_counters.get(key, 0) + amount
        if key in ("groq_total", "gemini_total"):
            api_call_counters["grand_total"] = api_call_counters.get("grand_total", 0) + amount
        _save_counters()

def get_api_stats_text():
    with api_counter_lock:
        g = api_call_counters
        return (
            f"Groq: {g['groq_total']} طلب "
            f"(✅{g['groq_success']} ❌{g['groq_fail']})  |  "
            f"Gemini: {g['gemini_total']} طلب "
            f"(✅{g['gemini_success']} ❌{g['gemini_fail']})"
        )

# =====================================================================
# 🤖 استدعاء الـ AI مع تدوير تلقائي للمفاتيح والموديلات
# =====================================================================
def call_ai_with_fallback(messages_payload, max_tokens=120, temperature=0.0,
                          require_json=True, log_fn=None):
    global active_model_name, current_key_index, current_model_index, use_gemini_fallback, client

    for k_idx, key in enumerate(GROQ_API_KEYS):
        try:
            tmp_client = Groq(api_key=key)
        except Exception:
            continue

        for m_idx, model in enumerate(GROQ_MODELS):
            current_key_index   = k_idx
            current_model_index = m_idx
            active_model_name   = model
            client              = tmp_client

            if app_instance:
                app_instance._update_api_status()

            try:
                _inc("groq_total")

                # FIX: response_format=None يسبب خطأ في Groq API
                kwargs = dict(
                    messages    = messages_payload,
                    model       = model,
                    max_tokens  = max_tokens,
                    temperature = temperature,
                )
                if require_json:
                    kwargs["response_format"] = {"type": "json_object"}

                resp = tmp_client.chat.completions.create(**kwargs)
                _inc("groq_success")
                if log_fn:
                    log_fn(f"✅ Groq نجح [{model.split('/')[-1]}] مفتاح#{k_idx+1}")
                use_gemini_fallback = False
                return resp.choices[0].message.content
            except Exception as e:
                _inc("groq_fail")
                if log_fn:
                    log_fn(f"⚠️ Groq [{model.split('/')[-1]}] مفتاح#{k_idx+1} فشل، جاري تجربة التالي...")

    if log_fn:
        log_fn("⚠️ كل مفاتيح وموديلات Groq فشلت → التحويل لـ Gemini الاحتياطي...")
    try:
        _inc("gemini_total")
        result = call_gemini(messages_payload, max_tokens, log_fn)
        _inc("gemini_success")
        use_gemini_fallback = True
        if log_fn:
            log_fn("✅ Gemini الاحتياطي نجح")
        return result
    except Exception as e:
        _inc("gemini_fail")
        if log_fn:
            log_fn(f"❌ Gemini أيضاً فشل: {str(e)[:80]}")

    raise Exception("كل الـ APIs فشلت - تمت الإضافة لطابور الإعادة")


def call_gemini(messages_payload, max_tokens=500, log_fn=None):
    parts = []
    for m in messages_payload:
        if isinstance(m.get("content"), list):
            for block in m["content"]:
                if block["type"] == "text":
                    parts.append({"text": block["text"]})
                elif block["type"] == "image_url":
                    url = block["image_url"]["url"]
                    if url.startswith("data:image/jpeg;base64,"):
                        b64 = url.split(",", 1)[1]
                        parts.append({
                            "inlineData": {"mimeType": "image/jpeg", "data": b64}
                        })
        else:
            parts.append({"text": str(m.get("content", ""))})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.0}
    }
    url = f"{GEMINI_API_URL}?key={GEMINI_API_KEY}"
    res = requests.post(url, json=payload, timeout=30)
    if res.status_code != 200:
        raise Exception(f"Gemini HTTP {res.status_code}: {res.text[:200]}")
    data = res.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


# =====================================================================
# 🔁 طابور الـ AI المحمي (لا تضيع عملية)
# =====================================================================
ai_retry_queue = queue.Queue()

def ai_retry_worker():
    while True:
        time.sleep(120)
        pending = []
        while not ai_retry_queue.empty():
            try:
                item = ai_retry_queue.get_nowait()
                pending.append(item)
            except queue.Empty:
                break

        for item in pending:
            try:
                result = call_ai_with_fallback(
                    item["payload"],
                    max_tokens   = item.get("max_tokens", 120),
                    require_json = item.get("require_json", True),
                )
                if item.get("callback"):
                    item["callback"](result)
                with queue_lock:
                    if item in ai_queue_items:
                        ai_queue_items.remove(item)
            except Exception:
                item["attempt"] = item.get("attempt", 1) + 1
                ai_retry_queue.put(item)
            finally:
                if hasattr(ai_retry_queue, '_unfinished_tasks'):
                    ai_retry_queue.task_done()

threading.Thread(target=ai_retry_worker, daemon=True).start()


def call_ai_safe(messages_payload, callback, error_cb=None,
                 max_tokens=120, require_json=True, log_fn=None, op_type="معالجة بيانات"):
    def _run():
        try:
            result = call_ai_with_fallback(
                messages_payload, max_tokens=max_tokens,
                require_json=require_json, log_fn=log_fn
            )
            callback(result)
        except Exception as e:
            if log_fn:
                log_fn(f"❌ الـ AI فشل كلياً: {e} → تمت الإضافة لطابور الإعادة المحمي ⏳")

            item_data = {
                "payload":      messages_payload,
                "callback":     callback,
                "error_cb":     error_cb,
                "max_tokens":   max_tokens,
                "require_json": require_json,
                "attempt":      1,
                "type":         op_type,
                "timestamp":    datetime.now().strftime('%H:%M:%S')
            }
            with queue_lock:
                ai_queue_items.append(item_data)
            ai_retry_queue.put(item_data)
            if error_cb:
                error_cb(e)

    threading.Thread(target=_run, daemon=True).start()


# =====================================================================
# 📱 بوابات واتساب المحسّنة
# =====================================================================
WHATSAPP_SERVER_URL = os.getenv("WHATSAPP_SERVER_URL", "http://localhost:8080")
WHATSAPP_API_KEY    = os.getenv("WHATSAPP_API_KEY", "")
WHATSAPP_INSTANCE   = os.getenv("WHATSAPP_INSTANCE", "")

whatsapp_retry_queue = queue.Queue()

def send_whatsapp_message(phone, text):
    phone = phone.strip()
    if phone.startswith("01"):
        phone = "2" + phone
    elif phone.startswith("+201"):
        phone = phone.replace("+", "")

    url     = f"{WHATSAPP_SERVER_URL}/message/sendText/{WHATSAPP_INSTANCE}"
    headers = {"Content-Type": "application/json", "apikey": WHATSAPP_API_KEY}
    payload = {
        "number": phone,
        "text": text,
        "delay": 1200,
        "linkPreview": False
    }
    try:
        res       = requests.post(url, json=payload, headers=headers, timeout=12)
        resp_text = res.text.lower()

        if res.status_code in [200, 201]:
            return "SUCCESS"
        if "not registered" in resp_text or "not on whatsapp" in resp_text or "not found" in resp_text:
            return "NOT_ON_WHATSAPP"
        if app_instance:
            app_instance.log(f"⚠️ [واتساب] كود: {res.status_code} | رد: {res.text[:120]}")
        return f"SERVER_ERROR_{res.status_code}"
    except Exception as e:
        if app_instance:
            app_instance.log(f"❌ [واتساب] استثناء: {e}")
        return "CONNECTION_FAILED"

def whatsapp_retry_worker():
    while True:
        time.sleep(120)
        if not whatsapp_retry_queue.empty():
            postponed = []
            while not whatsapp_retry_queue.empty():
                try:
                    item        = whatsapp_retry_queue.get_nowait()
                    phone       = item["phone"]
                    text        = item["text"]
                    attempt     = item["attempt"]
                    phones_list = item.get("phones_list", [phone])
                    shot_path   = item.get("shot_path", "")

                    status = send_whatsapp_message(phone, text)
                    if status == "SUCCESS":
                        if app_instance:
                            app_instance.log(f"📱 [طابور الإعادة] تم إرسال الرسالة لـ: {phone} ✅")
                            if shot_path and os.path.exists(shot_path):
                                app_instance.send_whatsapp_image(phone, shot_path)
                        with queue_lock:
                            if item in whatsapp_queue_items:
                                whatsapp_queue_items.remove(item)
                    elif status == "NOT_ON_WHATSAPP":
                        idx = phones_list.index(phone) if phone in phones_list else -1
                        if idx != -1 and idx + 1 < len(phones_list):
                            next_phone = phones_list[idx + 1]
                            if app_instance:
                                app_instance.log(f"⚠️ {phone} مش على واتساب! التحويل للبديل: {next_phone}")
                            item["phone"]   = next_phone
                            item["attempt"] = 1
                            postponed.append(item)
                        else:
                            if app_instance:
                                app_instance.log(f"🚫 {phone} مش على واتساب ولا يوجد بديل. تم الإلغاء.")
                            if shot_path and os.path.exists(shot_path):
                                os.remove(shot_path)
                            with queue_lock:
                                if item in whatsapp_queue_items:
                                    whatsapp_queue_items.remove(item)
                    else:
                        item["attempt"] = attempt + 1
                        postponed.append(item)

                    whatsapp_retry_queue.task_done()
                except queue.Empty:
                    break
            for item in postponed:
                whatsapp_retry_queue.put(item)

threading.Thread(target=whatsapp_retry_worker, daemon=True).start()


# =====================================================================
# 🖼️ إعدادات معالجة الصور السريعة
# =====================================================================
IMAGE_QUALITY    = 60
MAX_IMAGE_WIDTH  = 800
MAX_IMAGE_HEIGHT = 600

def compress_image_fast(img, max_w=MAX_IMAGE_WIDTH, max_h=MAX_IMAGE_HEIGHT, quality=IMAGE_QUALITY):
    img.thumbnail((max_w, max_h), Image.BILINEAR)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return base64.b64encode(buf.getvalue()).decode()

def compress_image_hq(img, max_w=1280, max_h=960, quality=90):
    """جودة عالية لصور المكافآت عشان الـ AI يقدر يقرأ النص الصغير"""
    img = img.copy()
    img.thumbnail((max_w, max_h), Image.LANCZOS)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return base64.b64encode(buf.getvalue()).decode()


# =====================================================================
# 🖥️ نافذة مراقبة طوابير الإعادة
# =====================================================================
class QueueMonitorWindow(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("مراقب طوابير الإعادة - منير AI")
        self.geometry("560x450")
        self.attributes("-topmost", True)
        self.resizable(True, True)

        self.label = ctk.CTkLabel(
            self, text="🔄 العمليات المعلقة في طابور الإعادة المحمي",
            font=("Arial", 16, "bold"), text_color="#00FF66"
        )
        self.label.pack(pady=12)

        self.textbox = ctk.CTkTextbox(
            self, width=520, height=360,
            fg_color="#0b0b0b", text_color="#00FF00", font=("Consolas", 11)
        )
        self.textbox.pack(pady=10, fill="both", expand=True)

        self.update_loop()

    def update_loop(self):
        if not self.winfo_exists():
            return

        self.textbox.configure(state="normal")
        self.textbox.delete("1.0", "end")

        with queue_lock:
            self.textbox.insert("end", f"=== 🤖 طابور الـ AI ({len(ai_queue_items)} عملية معلقة) ===\n")
            if not ai_queue_items:
                self.textbox.insert("end", "   لا توجد عمليات AI معلقة حالياً.\n")
            for idx, item in enumerate(ai_queue_items, 1):
                self.textbox.insert("end", f" [{idx}] وقت الإضافة: {item.get('timestamp','🕒')} | المحاولة #{item['attempt']} | النوع: {item['type']}\n")

            self.textbox.insert("end", f"\n=== 📱 طابور واتساب ({len(whatsapp_queue_items)} رسالة معلقة) ===\n")
            if not whatsapp_queue_items:
                self.textbox.insert("end", "   لا توجد رسائل أو فواتير معلقة حالياً.\n")
            for idx, item in enumerate(whatsapp_queue_items, 1):
                self.textbox.insert("end", f" [{idx}] المحاولة #{item['attempt']} | الرقم الحالي: {item['phone']} | أرقام بديلة: {len(item.get('phones_list',[]))}\n")
                self.textbox.insert("end", f"     💬 نص: {item['text'][:45].strip()}...\n")

        self.textbox.configure(state="disabled")
        self.after(3000, self.update_loop)


# =====================================================================
# 🚀 التطبيق الرئيسي - منير AI راصد فارماڤلاي
# =====================================================================
class MuneerDynamicRadar(ctk.CTk):
    def __init__(self):
        super().__init__()
        global app_instance
        app_instance = self

        self.title("منير AI - راصد العملاء التلقائي v5.0")
        self.geometry("620x690")

        desktop_path                     = os.path.join(os.path.expanduser('~'), 'Desktop')
        self.csv_file                    = os.path.join(desktop_path, "Pharmacy_Sales_AI.csv")
        self.temp_dir                    = os.path.join(desktop_path, "muneer_temp_shots")
        self.button_template_path        = os.path.join(desktop_path, "button_fingerprint.png")
        self.button_points_template_path = os.path.join(desktop_path, "button_points_fingerprint.png")
        os.makedirs(self.temp_dir, exist_ok=True)

        self.prepare_csv_file()

        # ── الصور المخزنة في الذاكرة ──
        self.customer_info_image = None
        self.reward_points_image = None
        self.invoice_image       = None

        # ── أعلام التتبع ──
        self.customer_data_ready  = False
        self.capture_in_progress  = False

        self.temp_customer_data   = {"name": "", "phone": "", "phones_list": [], "reward_currency": 0}
        self.last_window_title    = ""
        self._customer_data_timer = None
        self._script_moving_mouse = False

        self.sct = mss.mss()
        self._build_ui()

        threading.Thread(target=self.window_watcher, daemon=True).start()

    def _build_ui(self):
        ctk.set_appearance_mode("dark")

        self.label = ctk.CTkLabel(
            self, text="منير AI - راصد العملاء التلقائي v5.0",
            font=("Arial", 22, "bold"), text_color="#00FF66"
        )
        self.label.pack(pady=12)

        self.api_status_label = ctk.CTkLabel(
            self, text="⚡ API: Groq مفتاح#1 | موديل: llama-4-scout",
            font=("Arial", 11), text_color="#AAAAAA"
        )
        self.api_status_label.pack()

        self.btn_capture = ctk.CTkButton(
            self, text="🎯 تحديد بصمة الزر الأصفر (بيانات العميل)",
            command=self.start_capture_thread,
            fg_color="#FFCC00", text_color="#000", width=340, height=38
        )
        self.btn_capture.pack(pady=6)

        self.btn_points_fingerprint = ctk.CTkButton(
            self, text="🏆 تحديد بصمة زر نقاط المكافآت",
            command=self.start_capture_points_button_thread,
            fg_color="#FFCC00", text_color="#000", width=340, height=38
        )
        self.btn_points_fingerprint.pack(pady=4)

        self.btn_open_monitor = ctk.CTkButton(
            self, text="🔄 فتح مراقب طابور الإعادة المحمي",
            command=self.open_queue_monitor,
            fg_color="#00FF66", text_color="#000", font=("Arial", 13, "bold"), width=340, height=38
        )
        self.btn_open_monitor.pack(pady=4)

        self.status_frame = ctk.CTkFrame(self, fg_color="#1a1a1a")
        self.status_frame.pack(fill="x", padx=20, pady=8)

        self.customer_label = ctk.CTkLabel(
            self.status_frame, text="البيانات المخزنة: في انتظار العميل...",
            font=("Arial", 14, "bold"), text_color="#FFFFFF"
        )
        self.customer_label.pack(pady=12)

        self.textbox = ctk.CTkTextbox(
            self, width=560, height=260,
            fg_color="#000000", text_color="#00FF00", font=("Consolas", 11)
        )
        self.textbox.pack(pady=8)

        self.log("🚀 النظام جاهز مع الحماية الكاملة ومراقبة فارماڤلاي!")
        self.log("📋 التدفق الجديد: بيانات العميل → نقاط المكافآت → انتظار مفتاح C → الفاتورة → AI دفعي")

    def open_queue_monitor(self):
        QueueMonitorWindow(self)

    def log(self, message):
        def update_text():
            self.textbox.configure(state="normal")
            line_count = int(self.textbox.index("end-1c").split(".")[0])
            if line_count > 200:
                self.textbox.delete("1.0", "50.0")
            self.textbox.insert("end", f"\n[{datetime.now().strftime('%H:%M:%S')}] {message}")
            self.textbox.see("end")
            self.textbox.configure(state="disabled")
        self.after(0, update_text)

    def _update_api_status(self):
        def _do():
            if use_gemini_fallback:
                txt = "🟡 Gemini الاحتياطي نشط"
                col = "#FFD700"
            else:
                model_short = active_model_name.split("/")[-1][:20]
                txt = f"⚡ Groq مفتاح#{current_key_index+1} | {model_short}"
                col = "#00FF66"
            stats = get_api_stats_text()
            self.api_status_label.configure(
                text=f"{txt}   [{stats}]",
                text_color=col
            )
        self.after(0, _do)

    # =====================================================================
    # 👁️ مراقب النوافذ الذكي
    # =====================================================================
    def window_watcher(self):
        prev_title        = ""
        c_key_pressed     = False
        id_window_pending = False   # True لما نافذة الهوية ظهرت بدون C

        def _on_c_press(e):
            nonlocal c_key_pressed
            try:
                active = gw.getActiveWindow()
                if active and 'Pharmafly' in active.title:
                    c_key_pressed = True
            except Exception:
                pass

        keyboard.on_press_key('c', _on_c_press)
        keyboard.on_press_key('C', _on_c_press)

        while True:
            time.sleep(0.8)
            try:
                active = gw.getActiveWindow()
                if active is None:
                    continue
                curr_title = active.title.strip()

                # ── ظهور نافذة "بحث عن عميل" → مسح أي بيانات قديمة فوراً ──
                if (
                    'بحث عن عميل' in curr_title
                    and 'بحث عن عميل' not in prev_title
                    and (self.customer_data_ready or self.capture_in_progress)
                ):
                    self.log("🔍 بحث عن عميل جديد → مسح البيانات القديمة...")
                    self._cancel_customer_expiry_timer()
                    self._clear_stored_data()
                    c_key_pressed     = False
                    id_window_pending = False

                # ── اختفاء نافذة "بحث عن عميل" → بدء التقاط بيانات العميل ──
                elif (
                    'بحث عن عميل' in prev_title
                    and 'بحث عن عميل' not in curr_title
                    and 'Pharmafly' in curr_title
                    and not self.capture_in_progress
                ):
                    self.log("🔍 تم إغلاق بحث العميل → جاري التقاط البيانات الآن...")
                    self.capture_in_progress = True
                    self._sync_capture_customer_info()

                # ── ظهور نافذة "ادخل رقم التعريف الخاص بك" ──
                elif (
                    'ادخل رقم التعريف الخاص بك' in curr_title
                    and 'ادخل رقم التعريف الخاص بك' not in prev_title
                ):
                    if self.capture_in_progress:
                        self.log("⏳ [انتظار] الالتقاط لا يزال جارياً... انتظار الدورة القادمة.")
                        prev_title = curr_title
                        continue

                    if not self.customer_data_ready:
                        self.log("🚫 [حماية] تم اكتشاف نافذة الهوية لكن بيانات العميل غير جاهزة. تم التخطي.")
                        self._clear_stored_data()
                        c_key_pressed = False
                        prev_title    = curr_title
                        continue

                    if c_key_pressed:
                        self.log("📸 [مفتاح C] تم تأكيد البيع! جاري التقاط الفاتورة وبدء معالجة AI الدفعية...")
                        self._cancel_customer_expiry_timer()
                        id_window_pending = False
                        threading.Thread(target=self.capture_invoice_and_process, daemon=True).start()
                        c_key_pressed = False
                    else:
                        self.log("⚠️ ظهرت نافذة الهوية بدون مفتاح C → في انتظار اختفائها للبدء من الأول.")
                        id_window_pending = True

                # ── اختفاء نافذة "ادخل رقم التعريف" بدون تأكيد → إعادة ضبط كاملة + إعادة التقاط ──
                elif (
                    'ادخل رقم التعريف الخاص بك' in prev_title
                    and 'ادخل رقم التعريف الخاص بك' not in curr_title
                    and id_window_pending
                ):
                    self.log("🔄 اختفت نافذة الهوية بدون تأكيد → مسح البيانات وإعادة التقاط من الأول...")
                    self._cancel_customer_expiry_timer()
                    self._clear_stored_data()
                    c_key_pressed     = False
                    id_window_pending = False
                    self.after(0, lambda: self.customer_label.configure(
                        text="🔄 إعادة التقاط بيانات العميل..."
                    ))
                    # إعادة التقاط بيانات العميل تلقائياً
                    self.capture_in_progress = True
                    threading.Thread(target=self._sync_capture_customer_info, daemon=True).start()

                prev_title = curr_title
            except Exception:
                pass

    # =====================================================================
    # 📸 التقاط بيانات العميل (متزامن - يمنع التعارض)
    # =====================================================================
    def _sync_capture_customer_info(self):
        try:
            # 1. النقر على الزر الأصفر
            if not os.path.exists(self.button_template_path):
                self.log("⚠️ الرجاء تحديد بصمة الزر الأصفر أولاً!")
                self.capture_in_progress = False
                return

            btn_location = pyautogui.locateCenterOnScreen(
                self.button_template_path, confidence=0.7, grayscale=True
            )

            if not btn_location:
                self.log("❌ الزر الأصفر غير موجود على الشاشة.")
                self.capture_in_progress = False
                return

            pyautogui.click(btn_location)
            time.sleep(0.8)

            # 2. البحث عن نافذة معلومات العميل
            customer_window = None
            for w in gw.getAllWindows():
                if w.title and any(word in w.title for word in ["معلومات", "تفاصيل", "بيانات", "بحث"]):
                    customer_window = w
                    break

            if customer_window:
                region = {
                    "left":   customer_window.left,
                    "top":    customer_window.top,
                    "width":  customer_window.width,
                    "height": customer_window.height
                }
                shot = self.sct.grab(region)
                self.customer_info_image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                self.log("✅ تم التقاط وتخزين صورة بيانات العميل.")
                keyboard.press_and_release('esc')
                time.sleep(0.3)
            else:
                self.log("⚠️ لم يتم العثور على نافذة معلومات العميل.")
                self.capture_in_progress = False
                return

            # 3. التقاط نقاط المكافآت (إن وُجدت بصمة الزر)
            if os.path.exists(self.button_points_template_path):
                time.sleep(0.5)
                pts_location = pyautogui.locateCenterOnScreen(
                    self.button_points_template_path, confidence=0.70, grayscale=True
                )
                if pts_location:
                    pyautogui.click(pts_location)
                    time.sleep(1.0)
                    shot = self.sct.grab(self.sct.monitors[0])
                    self.reward_points_image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                    # حفظ نسخة للفحص على الديسكتوب
                    try:
                        debug_path = os.path.join(os.path.expanduser("~"), "Desktop", "debug_reward_last.png")
                        self.reward_points_image.save(debug_path)
                        self.log(f"✅ تم التقاط وتخزين صورة نقاط المكافآت. (نسخة فحص: debug_reward_last.png)")
                    except Exception:
                        self.log("✅ تم التقاط وتخزين صورة نقاط المكافآت.")
                    keyboard.press_and_release('esc')
                    time.sleep(0.3)
                else:
                    self.log("⚠️ لم يتم العثور على زر نقاط المكافآت.")
            else:
                self.log("ℹ️ بصمة زر المكافآت غير محددة، سيتم التخطي.")

            # 4. تمييز البيانات كجاهزة
            self.customer_data_ready = True
            self.capture_in_progress = False

            self.log("✅ تم التقاط بيانات العميل كاملاً. في انتظار تأكيد البيع (مفتاح C)...")
            self.log("⏳ بدء مؤقت الانتهاء (دقيقتان)...")
            self._start_customer_expiry_timer()
            self.after(0, lambda: self.customer_label.configure(
                text="📸 تم التقاط بيانات العميل | في انتظار مفتاح C + نافذة الهوية..."
            ))

        except Exception as e:
            self.log(f"❌ خطأ في التقاط بيانات العميل: {e}")
            self.capture_in_progress = False
            self.customer_data_ready = False

    # =====================================================================
    # ⏱️ مؤقت انتهاء صلاحية البيانات (120 ثانية)
    # =====================================================================
    def _start_customer_expiry_timer(self):
        self._cancel_customer_expiry_timer()

        def _expire():
            if self.customer_data_ready:
                self.log("⏰ [مؤقت] مرّت دقيقتان بدون تأكيد بيع → جاري مسح البيانات المخزنة.")
                self._clear_stored_data()
                self.after(0, lambda: self.customer_label.configure(
                    text="البيانات المخزنة: في انتظار العميل..."
                ))

        self._customer_data_timer = threading.Timer(120.0, _expire)
        self._customer_data_timer.daemon = True
        self._customer_data_timer.start()

    def _cancel_customer_expiry_timer(self):
        if self._customer_data_timer and self._customer_data_timer.is_alive():
            self._customer_data_timer.cancel()
            self._customer_data_timer = None

    def _clear_stored_data(self):
        self.customer_info_image = None
        self.reward_points_image = None
        self.invoice_image       = None
        self.customer_data_ready = False
        self.capture_in_progress = False
        self.temp_customer_data  = {"name": "", "phone": "", "phones_list": [], "reward_currency": 0}
        self.log("🗑️ تم مسح جميع البيانات المخزنة.")

    # =====================================================================
    # 📸 الخطوة 2: التقاط الفاتورة + إرسال الدفعة للـ AI
    # =====================================================================
    def capture_invoice_and_process(self):
        try:
            time.sleep(0.5)

            shot = self.sct.grab(self.sct.monitors[0])
            self.invoice_image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            self.log("📸 تم التقاط صورة الفاتورة كاملة.")

            invoice_path = os.path.join(self.temp_dir, f"invoice_{datetime.now().strftime('%H%M%S%f')}.jpg")
            self.invoice_image.save(invoice_path, format="JPEG", quality=IMAGE_QUALITY, optimize=True)

            if self.customer_info_image is None:
                self.log("🚫 [حماية] لا توجد صورة بيانات عميل مخزنة. تعذّرت المعالجة.")
                self._clear_stored_data()
                return

            self.log("🤖 جاري بدء المعالجة الدفعية بالـ AI لجميع الصور المُلتقطة...")
            self.after(0, lambda: self.customer_label.configure(
                text="🤖 الـ AI يعالج الدفعة..."
            ))
            self._send_batch_to_ai(invoice_path)

        except Exception as e:
            self.log(f"❌ خطأ في التقاط الفاتورة: {e}")
            self._clear_stored_data()

    def _send_batch_to_ai(self, invoice_path):
        try:
            customer_b64 = compress_image_fast(self.customer_info_image)
            invoice_b64  = compress_image_fast(self.invoice_image)

            content_blocks = [
                {"type": "text",      "text": self._build_batch_prompt()},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{customer_b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{invoice_b64}"}},
            ]

            if self.reward_points_image is not None:
                # جودة عالية لصورة المكافآت عشان الـ AI يقرأ الأرقام صح
                reward_b64 = compress_image_hq(self.reward_points_image)
                content_blocks.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{reward_b64}"}}
                )

            messages_payload = [{"role": "user", "content": content_blocks}]

            def on_batch_result(text):
                try:
                    data = json.loads(text)

                    name           = data.get('name', '').strip()
                    raw_phone      = data.get('phone', '').strip()
                    total          = float(data.get('total', 0))
                    reward_currency = float(data.get('reward_currency', 0))

                    # تنظيف الاسم
                    name = re.sub(r'^(أستاذ|استاذ|دكتور|د\.|مستر|العميل)\s+', '', name).strip()
                    if not name:
                        name = "عميل نقدي"

                    # استخراج كل الأرقام
                    all_extracted = re.findall(r'01\d{9}', raw_phone)
                    seen          = set()
                    phones_list   = [p for p in all_extracted if not (p in seen or seen.add(p))]
                    primary_phone = phones_list[0] if phones_list else ""

                    # حساب النقاط
                    points = int(total / 100) if total >= 100 else 0

                    # حفظ في الـ CSV
                    with open(self.csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                        writer = csv.writer(f)
                        writer.writerow([name, primary_phone, total, points, reward_currency,
                                         datetime.now().strftime('%Y-%m-%d %H:%M:%S')])

                    if reward_currency == 0 and self.reward_points_image is not None:
                        self.log("⚠️ [DEBUG] صورة المكافآت موجودة لكن القيمة جاءت 0 - ممكن الـ AI مش قارياها صح")
                    self.log(f"💾 تم الحفظ: {name} | {total} جنيه | {points} نقطة | {reward_currency} مكافأة")
                    self._update_api_status()

                    # إرسال واتساب
                    if phones_list and name != "عميل نقدي":
                        threading.Thread(
                            target=self._send_whatsapp_batch,
                            args=(name, phones_list, total, points, reward_currency, invoice_path),
                            daemon=True
                        ).start()
                    else:
                        self.log("⚠️ عميل نقدي أو لا يوجد رقم هاتف → تخطي واتساب.")
                        if os.path.exists(invoice_path):
                            os.remove(invoice_path)

                    self._clear_stored_data()
                    self.after(0, lambda: self.customer_label.configure(
                        text="✅ اكتمل البيع! في انتظار العميل التالي..."
                    ))

                except Exception as e:
                    self.log(f"❌ فشل تحليل نتيجة الـ AI الدفعي: {e}")
                    self._add_to_retry_queue(messages_payload, invoice_path)

            def on_batch_error(e):
                self.log(f"❌ الـ AI الدفعي فشل: {e} → تمت الإضافة لطابور الإعادة")
                self._add_to_retry_queue(messages_payload, invoice_path)

            call_ai_safe(
                messages_payload,
                callback  = on_batch_result,
                error_cb  = on_batch_error,
                max_tokens = 200,
                op_type   = "معالجة فاتورة دفعية (3 صور)"
            )

        except Exception as e:
            self.log(f"❌ خطأ في إرسال الدفعة للـ AI: {e}")
            self._add_to_retry_queue(None, invoice_path)

    def _build_batch_prompt(self):
        return (
            "You are analyzing screenshots from a pharmacy POS system (Pharmafly). Extract data precisely.\n\n"
            "IMAGES PROVIDED:\n"
            "- Image 1: Customer info window - contains customer name and phone numbers\n"
            "- Image 2: Full invoice screen - contains the final sale total\n"
            "- Image 3 (if present): Reward points POPUP window - contains reward currency value\n\n"
            "EXTRACTION RULES:\n"
            "1. name: From customer info window. Remove titles: استاذ, أستاذ, دكتور, د., مستر, العميل\n"
            "2. phone: ALL numbers starting with 01 (exactly 11 digits). Multiple = comma-separated\n"
            "3. total: The FINAL NET TOTAL from invoice after all discounts (look for: الاجمالي, صافي, المجموع)\n"
            "4. reward_currency: CRITICAL FIELD\n"
            "   - Look in Image 3 (the popup/dialog box) for text like: المكافئ بالعملة = 5.76\n"
            "   - Also look for: المكافئ بالعمله, مكافئ عملة, reward currency\n"
            "   - The value is a NUMBER (decimal allowed) appearing after = or : sign\n"
            "   - This is NOT the same as رصيد المكافآت المستهلك (ignore that)\n"
            "   - If Image 3 is missing OR you cannot find the value clearly: return 0\n"
            "   - If you see a popup with any number next to المكافئ: return that number\n\n"
            "OUTPUT: valid JSON only, no extra text:\n"
            '{"name": "...", "phone": "...", "total": 0.0, "reward_currency": 0.0}'
        )

    def _add_to_retry_queue(self, messages_payload, invoice_path):
        if messages_payload:
            item_data = {
                "payload":      messages_payload,
                "callback":     None,
                "error_cb":     None,
                "max_tokens":   200,
                "require_json": True,
                "attempt":      1,
                "type":         "إعادة معالجة فاتورة دفعية",
                "timestamp":    datetime.now().strftime('%H:%M:%S'),
                "invoice_path": invoice_path
            }
            with queue_lock:
                ai_queue_items.append(item_data)
            ai_retry_queue.put(item_data)
        self._clear_stored_data()

    def _send_whatsapp_batch(self, name, phones_list, total, points, reward_currency, invoice_path):
        """يُرسل رسالة واتساب وصورة الفاتورة للعميل - يجرّب كل الأرقام قبل الاستسلام."""

        # بناء الرسالة بالعربي
        reward_line = ""
        if reward_currency and float(reward_currency) > 0:
            reward_line = f"💰 *رصيد الخصم المتاح:* `{reward_currency} جنيه` ينتظرك في زيارتك القادمة! 🎯\n"

        points_line = f"🪙 *النقاط المُضافة:* `+{points} نقطة` 🔥\n\n"

        msg_text = (
            f"🌟 *عميلنا العزيز: {name}* 🌟\n\n"
            f"يسعدنا إعلامك بأنه تم تسجيل مشترياتك بنجاح! 🎉\n\n"
            f"💵 *قيمة الفاتورة:* `{total} جنيه`\n"
            f"{reward_line}"
            f"{points_line}"
            f"🎁 *نقاطك تُترجَم لخصومات ومكافآت في زيارتك القادمة!* ✨\n\n"
            f"🌿 *صيدليتنا دائماً في خدمتك.. صحتك تهمنا!* 🌿\n\n"
        )

        sent_successfully = False
        for current_target in phones_list:
            self.log(f"📲 جاري المحاولة مع: {current_target}...")
            status = send_whatsapp_message(current_target, msg_text)

            if status == "SUCCESS":
                self.log(f"📱 تم إرسال واتساب لـ: {current_target} ✅")
                self.send_whatsapp_image(current_target, invoice_path)
                sent_successfully = True
                break

            elif status == "NOT_ON_WHATSAPP":
                self.log(f"⚠️ {current_target} غير مسجّل على واتساب، جاري تجربة الرقم التالي...")
                continue

            else:
                # فشل اتصال أو خطأ سيرفر → أضف لطابور الإعادة
                self.log(f"⚠️ فشل الإرسال لـ {current_target} ({status}) → تمت الإضافة لطابور الإعادة.")
                whatsapp_item = {
                    "phone":       current_target,
                    "text":        msg_text,
                    "attempt":     1,
                    "phones_list": phones_list,
                    "shot_path":   invoice_path
                }
                with queue_lock:
                    whatsapp_queue_items.append(whatsapp_item)
                whatsapp_retry_queue.put(whatsapp_item)
                sent_successfully = True  # الإعادة ستتكفل به
                break

        if not sent_successfully:
            self.log("🚫 جميع أرقام هذا العميل غير مسجّلة على واتساب! تم الإلغاء.")
            if os.path.exists(invoice_path):
                os.remove(invoice_path)

    # =====================================================================
    # 🏆 التقاط بصمة زر نقاط المكافآت
    # =====================================================================
    def start_capture_points_button_thread(self):
        threading.Thread(target=self.capture_points_button_fingerprint, daemon=True).start()

    def capture_points_button_fingerprint(self):
        self.log("⏳ حرّك المؤشر فوق زر 'نقاط المكافآت'.. الالتقاط بعد 3 ثوانٍ")
        time.sleep(3)
        try:
            x, y   = pyautogui.position()
            region = {"left": x - 30, "top": y - 15, "width": 60, "height": 30}
            with mss.mss() as sct:
                shot = sct.grab(region)
                img  = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            img.save(self.button_points_template_path)
            self.log("✅ تم حفظ بصمة زر نقاط المكافآت بنجاح.")
        except Exception as e:
            self.log(f"❌ فشل التقاط بصمة زر نقاط المكافآت: {e}")

    # =====================================================================
    # 🖱️ التقاط بصمة الزر الأصفر
    # =====================================================================
    def start_capture_thread(self):
        threading.Thread(target=self.capture_button_fingerprint, daemon=True).start()

    def capture_button_fingerprint(self):
        self.log("⏳ حرّك المؤشر فوق الزر الأصفر.. الالتقاط بعد 3 ثوانٍ")
        time.sleep(3)
        try:
            x, y   = pyautogui.position()
            region = {"left": x - 25, "top": y - 15, "width": 50, "height": 30}
            with mss.mss() as sct:
                shot = sct.grab(region)
                img  = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            img.save(self.button_template_path)
            self.log("✅ تم حفظ بصمة الزر الأصفر بنجاح.")
        except Exception as e:
            self.log(f"❌ فشل التقاط بصمة الزر: {e}")

    # =====================================================================
    # 📱 إرسال صورة الفاتورة عبر واتساب
    # =====================================================================
    def send_whatsapp_image(self, phone, image_path):
        try:
            phone = phone.strip()
            if phone.startswith("01"):
                phone = "2" + phone
            elif phone.startswith("+201"):
                phone = phone.replace("+", "")

            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()

            url     = f"{WHATSAPP_SERVER_URL}/message/sendMedia/{WHATSAPP_INSTANCE}"
            headers = {"Content-Type": "application/json", "apikey": WHATSAPP_API_KEY}
            payload = {
                "number":    phone,
                "mediatype": "image",
                "mimetype":  "image/jpeg",
                "media":     img_b64,
                "caption":   "",
                "delay":     1500
            }
            res = requests.post(url, json=payload, headers=headers, timeout=15)
            if res.status_code in [200, 201]:
                self.log("🖼️ تم إرسال صورة الفاتورة بنجاح ✅")
            else:
                self.log(f"⚠️ فشل إرسال الصورة: {res.status_code}")
        except Exception as e:
            self.log(f"❌ خطأ في إرسال صورة الفاتورة: {e}")
        finally:
            if os.path.exists(image_path):
                os.remove(image_path)

    # =====================================================================
    # 📁 تجهيز ملف الـ CSV
    # =====================================================================
    def prepare_csv_file(self):
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(['الاسم', 'الهاتف', 'المبلغ', 'النقاط', 'المكافأة_بالعملة', 'التوقيت'])


# =====================================================================
if __name__ == "__main__":
    app = MuneerDynamicRadar()
    app.mainloop()
