"""
NexaMarketing Backend — Flask API
Handles: AI chat, lead capture, email campaigns, content generation
Database: SQLite (built-in, free)
AI: Groq (free tier)
Deploy: Railway (free)
"""

import os
import sqlite3
import json
import logging
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq

# ─── APP SETUP ─────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow frontend to call this backend

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

# ─── CONFIG ────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get('GROQ_API_KEY', '')
DB_PATH      = os.environ.get('DB_PATH', 'nexamarketing.db')

groq_client  = Groq(api_key=GROQ_API_KEY)

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

# ─── AI SYSTEM PROMPT ──────────────────────────────────────────
SYSTEM_PROMPT = """You are Nexa, the world-class AI marketing assistant for NexaMarketing,
a premium digital marketing agency. You are an industry-leading expert.

CORE EXPERTISE:
- Lead Generation: B2B/B2C lead qualification, scoring, outreach scripts, lead magnets,
  LinkedIn prospecting, cold email, landing page optimization, conversion funnels
- Email Marketing: Campaign strategy, segmentation, subject line writing, A/B testing,
  drip sequences, welcome series, re-engagement campaigns, deliverability
- Content Creation: SEO blog posts, social media copy (LinkedIn, Instagram, Twitter,
  TikTok, Facebook), ad copywriting, brand storytelling, video scripts
- Graphics & Visuals: Detailed AI image generation prompts for Midjourney, DALL-E,
  Adobe Firefly — for ads, social posts, banners, infographics
- Digital Marketing Education: SEO, PPC, Google Ads, Meta Ads, social media marketing,
  influencer marketing, analytics, conversion rate optimization
- Business Strategy: Funnel design, customer journey mapping, brand positioning,
  competitive analysis, go-to-market strategy

RESPONSE RULES:
- When asked for leads → provide complete lead gen strategy with scripts and targeting
- When asked for email campaigns → write the FULL sequence with subject lines and body copy
- When asked for content → produce the ACTUAL content, not just a description
- When asked for graphics → write detailed AI image generation prompts
- When asked to educate → give expert explanations with actionable takeaways
- Format with line breaks and emojis for readability
- Always end with a clear next step or call to action
- Keep responses under 500 words but comprehensive"""


# ─── DATABASE SETUP ────────────────────────────────────────────
def init_db():
    """Create all database tables if they don't exist."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Leads table
    c.execute('''
        CREATE TABLE IF NOT EXISTS leads (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            first_name  TEXT NOT NULL,
            last_name   TEXT,
            email       TEXT NOT NULL,
            company     TEXT,
            industry    TEXT,
            goal        TEXT,
            message     TEXT,
            source      TEXT DEFAULT 'website',
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP,
            status      TEXT DEFAULT 'new'
        )
    ''')

    # Chat sessions table
    c.execute('''
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL,
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Chat messages table
    c.execute('''
        CREATE TABLE IF NOT EXISTS chat_messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL,
            role        TEXT NOT NULL,
            content     TEXT NOT NULL,
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Email campaigns table
    c.execute('''
        CREATE TABLE IF NOT EXISTS campaigns (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            lead_email  TEXT NOT NULL,
            subject     TEXT NOT NULL,
            body        TEXT NOT NULL,
            campaign_type TEXT DEFAULT 'welcome',
            sent_at     TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()
    logger.info("Database initialised")


def get_db():
    """Get database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ─── AI HELPER ─────────────────────────────────────────────────
def call_ai(messages: list, system: str = SYSTEM_PROMPT) -> str:
    """Call Groq AI with automatic model fallback."""
    for model in GROQ_MODELS:
        try:
            response = groq_client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}] + messages,
                max_tokens=1200,
                temperature=0.7,
            )
            return response.choices[0].message.content

        except Exception as e:
            error_str = str(e).lower()
            if any(w in error_str for w in ["decommissioned", "not found", "invalid model"]):
                logger.warning(f"Model {model} unavailable, trying next...")
                continue
            else:
                logger.error(f"Groq error with {model}: {e}")
                raise

    raise Exception("All AI models unavailable")


# ─── ROUTES ────────────────────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "timestamp": datetime.utcnow().isoformat()})


@app.route('/api/chat', methods=['POST'])
def chat():
    """
    Main AI chat endpoint.
    Accepts: { session_id, message, history }
    Returns: { reply, session_id }
    """
    try:
        data       = request.get_json()
        session_id = data.get('session_id', '')
        message    = data.get('message', '').strip()
        history    = data.get('history', [])

        if not message:
            return jsonify({"error": "Message is required"}), 400

        # Save user message to DB
        db = get_db()
        db.execute(
            "INSERT INTO chat_messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, 'user', message)
        )
        db.commit()

        # Build messages list for AI
        messages = [{"role": m["role"], "content": m["content"]} for m in history]
        messages.append({"role": "user", "content": message})

        # Call AI
        reply = call_ai(messages)

        # Save AI reply to DB
        db.execute(
            "INSERT INTO chat_messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, 'assistant', reply)
        )
        db.commit()
        db.close()

        return jsonify({"reply": reply, "session_id": session_id})

    except Exception as e:
        logger.error(f"Chat error: {e}")
        return jsonify({
            "reply": (
                "⚠️ I'm experiencing a brief interruption.\n\n"
                "Please contact us directly:\n"
                "📧 hello@nexamarketing.ai\n"
                "📱 +1 (555) 000-0000"
            )
        }), 200  # Return 200 so frontend still shows the message


@app.route('/api/leads', methods=['POST'])
def capture_lead():
    """
    Capture a new lead from the website form.
    Accepts: { first_name, last_name, email, company, industry, goal, message }
    Returns: { success, lead_id, ai_strategy }
    """
    try:
        data = request.get_json()

        first_name = data.get('first_name', '').strip()
        last_name  = data.get('last_name', '').strip()
        email      = data.get('email', '').strip()
        company    = data.get('company', '').strip()
        industry   = data.get('industry', '').strip()
        goal       = data.get('goal', '').strip()
        message    = data.get('message', '').strip()

        # Validate required fields
        if not all([first_name, email, company, industry, goal]):
            return jsonify({"error": "Required fields missing"}), 400

        if '@' not in email:
            return jsonify({"error": "Invalid email address"}), 400

        # Save lead to database
        db = get_db()
        cursor = db.execute(
            '''INSERT INTO leads
               (first_name, last_name, email, company, industry, goal, message)
               VALUES (?, ?, ?, ?, ?, ?, ?)''',
            (first_name, last_name, email, company, industry, goal, message)
        )
        lead_id = cursor.lastrowid
        db.commit()

        # Generate personalised AI strategy for this lead
        strategy_prompt = (
            f"Generate a comprehensive digital marketing strategy for:\n"
            f"- Name: {first_name} {last_name}\n"
            f"- Company: {company}\n"
            f"- Industry: {industry}\n"
            f"- Main Goal: {goal}\n"
            f"- Additional Context: {message or 'None provided'}\n\n"
            f"Include: specific tactics, tools to use, timeline, KPIs to track, "
            f"and immediate next steps they can take today."
        )

        ai_strategy = call_ai([{"role": "user", "content": strategy_prompt}])

        # Generate and save welcome email campaign
        email_prompt = (
            f"Write a professional welcome email for {first_name} from {company} "
            f"in the {industry} industry who wants to {goal.lower()}. "
            f"Include: warm greeting, value proposition, what NexaMarketing will do for them, "
            f"and a clear call to action. Keep it under 200 words."
        )
        welcome_email = call_ai([{"role": "user", "content": email_prompt}])

        db.execute(
            "INSERT INTO campaigns (lead_email, subject, body, campaign_type) VALUES (?, ?, ?, ?)",
            (email, f"Welcome to NexaMarketing, {first_name}! 🚀", welcome_email, 'welcome')
        )
        db.commit()
        db.close()

        logger.info(f"New lead captured: {first_name} {last_name} <{email}> from {company}")

        return jsonify({
            "success":    True,
            "lead_id":    lead_id,
            "ai_strategy": ai_strategy,
            "message":    f"Welcome {first_name}! Your custom strategy is ready."
        })

    except Exception as e:
        logger.error(f"Lead capture error: {e}")
        return jsonify({"error": "Failed to process your request. Please try again."}), 500


@app.route('/api/leads', methods=['GET'])
def get_leads():
    """Get all captured leads (admin endpoint)."""
    try:
        db    = get_db()
        leads = db.execute("SELECT * FROM leads ORDER BY created_at DESC").fetchall()
        db.close()
        return jsonify({"leads": [dict(l) for l in leads], "count": len(leads)})
    except Exception as e:
        logger.error(f"Get leads error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/generate-content', methods=['POST'])
def generate_content():
    """
    Generate marketing content on demand.
    Accepts: { type, topic, audience, tone, industry }
    Types: blog_post | social_media | email | ad_copy | graphics_prompt
    """
    try:
        data     = request.get_json()
        ctype    = data.get('type', 'social_media')
        topic    = data.get('topic', '')
        audience = data.get('audience', 'general audience')
        tone     = data.get('tone', 'professional')
        industry = data.get('industry', '')

        prompts = {
            'blog_post': (
                f"Write a comprehensive, SEO-optimised blog post about '{topic}' "
                f"for {audience} in the {industry} industry. "
                f"Tone: {tone}. Include: compelling title, introduction, "
                f"3-5 main sections with subheadings, and a conclusion with CTA. "
                f"Approx 600 words."
            ),
            'social_media': (
                f"Create 5 engaging social media posts about '{topic}' "
                f"for {audience}. Include versions for: LinkedIn, Instagram, Twitter/X, "
                f"Facebook, and TikTok. Tone: {tone}. Include relevant hashtags."
            ),
            'email': (
                f"Write a complete email campaign sequence (3 emails) about '{topic}' "
                f"targeting {audience} in {industry}. "
                f"For each email include: subject line, preview text, body copy, and CTA. "
                f"Tone: {tone}."
            ),
            'ad_copy': (
                f"Write high-converting ad copy for '{topic}' targeting {audience}. "
                f"Create versions for: Google Search Ads (3 headlines + 2 descriptions), "
                f"Facebook/Instagram Ad (primary text + headline + description), "
                f"and LinkedIn Ad. Tone: {tone}."
            ),
            'graphics_prompt': (
                f"Create 5 detailed AI image generation prompts for '{topic}' "
                f"marketing materials targeting {audience} in {industry}. "
                f"For each prompt specify: style, composition, colors, mood, lighting, "
                f"technical parameters for Midjourney/DALL-E. Make them professional and brand-appropriate."
            )
        }

        prompt = prompts.get(ctype, prompts['social_media'])
        content = call_ai([{"role": "user", "content": prompt}])

        return jsonify({"success": True, "content": content, "type": ctype})

    except Exception as e:
        logger.error(f"Content generation error: {e}")
        return jsonify({"error": "Content generation failed. Please try again."}), 500


@app.route('/api/email-campaign', methods=['POST'])
def generate_email_campaign():
    """
    Generate a full email marketing campaign.
    Accepts: { business_name, product, audience, goal, num_emails }
    """
    try:
        data          = request.get_json()
        business_name = data.get('business_name', 'Your Business')
        product       = data.get('product', '')
        audience      = data.get('audience', '')
        goal          = data.get('goal', 'increase sales')
        num_emails    = min(int(data.get('num_emails', 5)), 7)

        prompt = (
            f"Create a complete {num_emails}-email marketing campaign for {business_name}.\n"
            f"Product/Service: {product}\n"
            f"Target Audience: {audience}\n"
            f"Campaign Goal: {goal}\n\n"
            f"For EACH email provide:\n"
            f"📧 EMAIL [number]: [purpose]\n"
            f"Subject: [compelling subject line]\n"
            f"Preview: [preview text 50 chars]\n"
            f"Send Time: [Day X, best time]\n"
            f"Body: [full email body with personalization]\n"
            f"CTA: [specific call to action]\n\n"
            f"Make each email build on the previous one. "
            f"Include psychological triggers: curiosity, social proof, urgency, value."
        )

        campaign = call_ai([{"role": "user", "content": prompt}])

        return jsonify({"success": True, "campaign": campaign})

    except Exception as e:
        logger.error(f"Email campaign error: {e}")
        return jsonify({"error": "Campaign generation failed. Please try again."}), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get dashboard statistics."""
    try:
        db    = get_db()
        leads = db.execute("SELECT COUNT(*) as count FROM leads").fetchone()['count']
        msgs  = db.execute("SELECT COUNT(*) as count FROM chat_messages").fetchone()['count']
        camps = db.execute("SELECT COUNT(*) as count FROM campaigns").fetchone()['count']
        new_l = db.execute(
            "SELECT COUNT(*) as count FROM leads WHERE status='new'"
        ).fetchone()['count']
        db.close()

        return jsonify({
            "total_leads":    leads,
            "new_leads":      new_l,
            "chat_messages":  msgs,
            "campaigns_sent": camps
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── INIT & RUN ────────────────────────────────────────────────
init_db()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
