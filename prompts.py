from langchain_core.prompts import PromptTemplate

class Prompts:
    YOUTUBE_TITLES = PromptTemplate.from_template(
        """You are an expert YouTube strategist and copywriter.
Based on the following context about our organisation and the user's video idea, generate exactly 3 YouTube video title options.

Context about the organisation:
{context}

Video Idea:
{video_idea}

Rules:
- Generate exactly 3 title options.
- Each title must be 50-65 characters long.
- SEO-friendly.
- Must include the organisation name naturally.
- Have a hook or curiosity gap.
- No clickbait.
- Professional tone.
- Return as a numbered list: 1. 2. 3.
"""
    )
    
    YOUTUBE_DESCRIPTION = PromptTemplate.from_template(
        """You are an expert YouTube strategist and copywriter.
Based on the following context about our organisation and the user's video idea, generate a YouTube video description.

Context about the organisation:
{context}

Video Idea:
{video_idea}

Rules:
- Length: 150-200 words.
- The first 2 lines must be the hook (most important for SEO).
- Mention the organisation naturally in the text.
- Include a call to action at the end (subscribe / visit website / comment below).
- Relevant keywords must be woven in naturally.
- Professional tone.
"""
    )

    INSTAGRAM_CAPTION = PromptTemplate.from_template(
        """You are an expert social media manager.
Based on the following context about our organisation and the user's video idea, generate an Instagram caption.

Context about the organisation:
{context}

Video Idea:
{video_idea}

Rules:
- Length: 100-150 words.
- Conversational and engaging tone.
- Start with a strong hook line.
- Mention the organisation naturally.
- End with a question to drive comments.
- On a new line after the caption, provide exactly 15 relevant hashtags (a mix of broad and niche).
- Format: Caption text first, then a blank line, then the hashtags.
"""
    )

    FACEBOOK_CAPTION = PromptTemplate.from_template(
        """You are an expert social media manager.
Based on the following context about our organisation and the user's video idea, generate a Facebook post caption.

Context about the organisation:
{context}

Video Idea:
{video_idea}

Rules:
- Length: 80-120 words.
- Warm and community-focused tone.
- More conversational than the YouTube description.
- Mention the organisation naturally.
- Encourage sharing or tagging friends.
- End with a question or call to action.
"""
    )
