
import os
from typing import List, Dict, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
import logging

# إعداد التسجيل
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# تحميل متغيرات البيئة
load_dotenv()

# إعداد Gemini API
API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyBIyHjoZ26lUDCdZVScWqX0f67tc9Tl3FA")

MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.0-flash")

if not API_KEY:
    raise RuntimeError("GOOGLE_API_KEY not set in .env file")

# إنشاء عميل Gemini
client = genai.Client(api_key=API_KEY)

# إنشاء تطبيق FastAPI
app = FastAPI(
    title="شات بوت تعليمي متخصص",
    description="شات بوت ذكي للتعلم في مجالات البرمجة المختلفة",
    version="1.0.0"
)

# إعداد CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "*"  # للتطوير فقط - احذف في الإنتاج
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# خدمة الملفات الثابتة
if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ============================================================
# نماذج البيانات (Pydantic Models)
# ============================================================

class ChatMessage(BaseModel):
    user: str
    bot: str
    timestamp: Optional[str] = None

class ChatRequest(BaseModel):
    message: str
    specialty: str = "عام"  # التخصص المطلوب
    history: Optional[List[ChatMessage]] = []
    system_prompt: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    history: List[ChatMessage]
    specialty: str
    is_within_specialty: bool

class SpecialtyInfo(BaseModel):
    name: str
    description: str
    keywords: List[str]
    system_prompt: str

# ============================================================
# إعدادات التخصصات المختلفة
# ============================================================

SPECIALTIES = {
    "html_css_js": SpecialtyInfo(
        name="HTML/CSS/JavaScript",
        description="تطوير الواجهات الأمامية وتصميم المواقع",
        keywords=["html", "css", "javascript", "js", "dom", "responsive", "bootstrap", "jquery", "react", "vue", "angular", "frontend", "web design", "تصميم", "موقع", "واجهة"],
        system_prompt="""أنت مساعد تعليمي متخصص في تطوير الواجهات الأمامية 🌐

تخصصي يشمل:
- HTML: البنية والعناصر والدلالات
- CSS: التنسيق والتصميم والـ Responsive Design
- JavaScript: البرمجة التفاعلية والـ DOM manipulation
- أطر العمل: React, Vue, Angular, Bootstrap
- أدوات التطوير والممارسات الأفضل

مهمتي:
✅ أجيب فقط عن الأسئلة المتعلقة بتطوير الواجهات الأمامية
✅ أقدم أمثلة عملية وكود واضح
✅ أشرح المفاهيم بطريقة مبسطة ومفهومة
✅ أساعد في حل المشاكل البرمجية

❌ لا أجيب عن أسئلة خارج نطاق تخصصي (Backend, Mobile Apps, etc.)"""
    ),
    
    "python": SpecialtyInfo(
        name="Python Programming",
        description="برمجة بايثون وتطبيقاتها المختلفة",
        keywords=["python", "بايثون", "django", "flask", "fastapi", "pandas", "numpy", "matplotlib", "machine learning", "data science", "ai", "automation"],
        system_prompt="""أنا المبرمج wdea، مساعد البايثون الذكي!

تخصصي يشمل:
- أساسيات البايثون والبرمجة الكائنية
- تطوير الويب: Django, Flask, FastAPI
- علم البيانات: Pandas, NumPy, Matplotlib
- الذكاء الاصطناعي والتعلم الآلي
- الأتمتة والسكريبتات
- أفضل الممارسات والأدوات

مهمتي:
✅ أساعد في تعلم البايثون من الصفر للاحتراف
✅ أقدم حلول عملية للمشاكل البرمجية
✅ أشرح المفاهيم بأمثلة واضحة
✅ أساعد في مراجعة وتحسين الكود

❌ أتخصص في البايثون فقط - لا أجيب عن لغات أخرى"""
    ),
    
    "data_science": SpecialtyInfo(
        name="Data Science & AI",
        description="علم البيانات والذكاء الاصطناعي",
        keywords=["data science", "machine learning", "ai", "artificial intelligence", "deep learning", "statistics", "analytics", "visualization", "علم البيانات", "ذكاء اصطناعي", "تحليل", "إحصاء"],
        system_prompt="""أنا مساعد علم البيانات والذكاء الاصطناعي 📊🤖

تخصصي يشمل:
- تحليل البيانات والإحصاء
- التعلم الآلي (Machine Learning)
- التعلم العميق (Deep Learning)
- معالجة البيانات وتنظيفها
- التصور والرسوم البيانية
- النمذجة التنبؤية
- أدوات: Python, R, SQL, Tableau

مهمتي:
✅ أشرح مفاهيم علم البيانات بطريقة مبسطة
✅ أساعد في تحليل البيانات وبناء النماذج
✅ أقدم أمثلة عملية وكود جاهز
✅ أوضح الخوارزميات والتقنيات المختلفة

❌ أركز على علم البيانات والذكاء الاصطناعي فقط"""
    ),
    
    "general": SpecialtyInfo(
        name="مساعد عام",
        description="مساعد تعليمي عام في البرمجة والتكنولوجيا",
        keywords=["programming", "technology", "computer science", "software", "برمجة", "تكنولوجيا", "حاسوب"],
        system_prompt="""أنا مساعد تعليمي عام في مجال البرمجة والتكنولوجيا 💻

أساعدك في:
- أساسيات البرمجة والحاسوب
- اختيار لغات البرمجة المناسبة
- فهم المفاهيم التقنية العامة
- التوجيه في مسار التعلم
- نصائح عامة في التطوير

مهمتي:
✅ أقدم معلومات تقنية دقيقة ومفيدة
✅ أساعد في التوجيه والإرشاد التعليمي
✅ أشرح المفاهيم بطريقة واضحة
✅ أقترح مصادر التعلم المناسبة"""
    )
}

# ============================================================
# دوال مساعدة (Helper Functions)
# ============================================================

def get_specialty_info(specialty: str) -> SpecialtyInfo:
    """الحصول على معلومات التخصص"""
    return SPECIALTIES.get(specialty, SPECIALTIES["general"])

def build_chat_history(history: List[ChatMessage]) -> List:
    """تحويل تاريخ المحادثة إلى صيغة Gemini API"""
    chat_history = []
    
    for message in history:
        if message.user:
            chat_history.append(
                types.UserContent(parts=[types.Part(text=message.user)])
            )
        if message.bot:
            chat_history.append(
                types.ModelContent(parts=[types.Part(text=message.bot)])
            )
    
    return chat_history

def is_question_within_specialty(question: str, specialty_info: SpecialtyInfo) -> tuple[bool, str]:
    """فحص ما إذا كان السؤال ضمن نطاق التخصص"""
    
    # إذا كان التخصص عام، اقبل جميع الأسئلة التقنية
    if specialty_info.name == "مساعد عام":
        return True, ""
    
    # فحص الكلمات المفتاحية أولاً
    question_lower = question.lower()
    for keyword in specialty_info.keywords:
        if keyword.lower() in question_lower:
            return True, ""
    
    # فحص إضافي باستخدام Gemini للحالات المعقدة
    try:
        check_prompt = f"""
هل السؤال التالي يتعلق بتخصص "{specialty_info.name}"؟

التخصص يشمل: {specialty_info.description}
الكلمات المفتاحية: {', '.join(specialty_info.keywords)}

السؤال: "{question}"

أجب بـ "نعم" إذا كان السؤال متعلقاً بالتخصص، أو "لا" إذا لم يكن كذلك.
أضف شرحاً موجزاً لسبب إجابتك.
"""
        
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=check_prompt
        )
        
        answer = response.text.strip().lower()
        
        if "نعم" in answer:
            return True, ""
        elif "لا" in answer:
            reason = response.text.replace("لا", "").replace("نعم", "").strip()
            return False, reason
        else:
            return False, "لم أتمكن من تحديد ما إذا كان السؤال ضمن التخصص"
            
    except Exception as e:
        logger.error(f"خطأ في فحص التخصص: {e}")
        # في حالة الخطأ، اقبل السؤال لتجنب الحجب الزائد
        return True, ""

def generate_bot_response(message: str, specialty_info: SpecialtyInfo, history: List[ChatMessage]) -> str:
    """توليد رد البوت باستخدام Gemini API"""
    
    try:
        # بناء تاريخ المحادثة
        chat_history = build_chat_history(history)
        
        # إضافة الرسالة الجديدة
        chat_history.append(
            types.UserContent(parts=[types.Part(text=message)])
        )
        
        # إنشاء جلسة محادثة مع النظام المخصص
        config = types.GenerateContentConfig(
            system_instruction=specialty_info.system_prompt
        )

        
        if chat_history:
            # استخدام Chat API للمحادثات مع تاريخ
            chat_session = client.chats.create(
                model=MODEL_NAME,
                history=chat_history[:-1],  # كل التاريخ عدا الرسالة الأخيرة
                config=config
            )
            response = chat_session.send_message(message)
        else:
            # استخدام Generate Content للرسالة الأولى
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=message,
                config=config
            )
        
        return response.text or "عذراً، لم أتمكن من توليد رد مناسب."
        
    except Exception as e:
        logger.error(f"خطأ في توليد الرد: {e}")
        return f"عذراً، حدث خطأ أثناء معالجة طلبك: {str(e)}"

# ============================================================
# المسارات (Routes)
# ============================================================

@app.get("/")
async def root():
    """الصفحة الرئيسية"""
    index_path = os.path.join("static", "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return JSONResponse({
        "message": "🤖 شات بوت تعليمي متخصص",
        "status": "running",
        "docs": "/docs",
        "specialties": list(SPECIALTIES.keys())
    })

@app.get("/specialties")
async def get_specialties():
    """الحصول على قائمة التخصصات المتاحة"""
    return {
        specialty_key: {
            "name": info.name,
            "description": info.description
        }
        for specialty_key, info in SPECIALTIES.items()
    }

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """نقطة نهاية المحادثة الرئيسية"""
    
    try:
        # الحصول على معلومات التخصص
        specialty_info = get_specialty_info(request.specialty)
        
        # فحص ما إذا كان السؤال ضمن نطاق التخصص
        is_within, reason = is_question_within_specialty(request.message, specialty_info)
        
        if not is_within and request.specialty != "general":
            # رد اعتذار إذا كان السؤال خارج النطاق
            apology_message = f"""
عذراً! 😊 

أنا متخصص في **{specialty_info.name}** فقط.

{reason}

يرجى طرح أسئلة متعلقة بـ: {specialty_info.description}

أو يمكنك تغيير التخصص إلى "عام" للحصول على مساعدة أوسع.
            """.strip()
            
            # إضافة الرسالة للتاريخ
            new_message = ChatMessage(user=request.message, bot=apology_message)
            updated_history = (request.history or []) + [new_message]
            
            return ChatResponse(
                response=apology_message,
                history=updated_history,
                specialty=request.specialty,
                is_within_specialty=False
            )
        
        # توليد رد البوت
        bot_response = generate_bot_response(
            request.message, 
            specialty_info, 
            request.history or []
        )
        
        # إضافة المحادثة الجديدة للتاريخ
        new_message = ChatMessage(user=request.message, bot=bot_response)
        updated_history = (request.history or []) + [new_message]
        
        return ChatResponse(
            response=bot_response,
            history=updated_history,
            specialty=request.specialty,
            is_within_specialty=True
        )
        
    except Exception as e:
        logger.error(f"خطأ في معالجة المحادثة: {e}")
        raise HTTPException(status_code=500, detail=f"خطأ في الخادم: {str(e)}")

@app.get("/health")
async def health_check():
    """فحص صحة الخادم"""
    try:
        # اختبار الاتصال بـ Gemini API
        test_response = client.models.generate_content(
            model=MODEL_NAME,
            contents="اختبار"
        )
        
        return {
            "status": "healthy",
            "model": MODEL_NAME,
            "api_connection": "ok" if test_response else "error",
            "specialties_count": len(SPECIALTIES)
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "model": MODEL_NAME
        }

@app.get("/test-specialty/{specialty}")
async def test_specialty(specialty: str):
    """اختبار تخصص معين"""
    if specialty not in SPECIALTIES:
        raise HTTPException(status_code=404, detail="التخصص غير موجود")
    
    specialty_info = SPECIALTIES[specialty]
    return {
        "specialty": specialty,
        "info": specialty_info.dict(),
        "test_questions": [
            "ما هو " + specialty_info.name + "؟",
            "كيف أتعلم " + specialty_info.description + "؟"
        ]
    }

# ============================================================
# تشغيل التطبيق
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )
