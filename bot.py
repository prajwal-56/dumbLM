from telegram import Update
from telegram.ext import ApplicationBuilder,CommandHandler, ContextTypes, MessageHandler, filters, TypeHandler
from telegram.constants import ParseMode
from dotenv import load_dotenv
from dumbLM_tg import reply
import os
import json
import datetime
# for BOT_TOKEN
load_dotenv()
BOT_TOKEN=os.getenv("BOT_TOKEN")

if not BOT_TOKEN:
    print("BOT_TOKEN isn't configured on env. create an .env and paste your BOT_TOKEN there")


# log 
LOG_FILE = "bot_log.jsonl"

async def log(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Only log updates that contain a message
    if not update.message:
        return

    user = update.effective_user
    chat = update.effective_chat

    log_entry = {
        "chat_id": chat.id,
        "user_id": user.id if user else None,
        "username": user.username if user else None,
        "first_name": user.first_name if user else None,
        "text": update.message.text or "[Non-text media]",
    }

    # Append as a single JSON line (ensure_ascii=False preserves emojis and non-English scripts)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")



async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    text = """
Hey, I'm *dumbLM*\\.

A small language model trained on _Friends_ \\(TV show\\) transcripts\\.

*To talk with me, just type smth and send\\!*

>Made by [P](https://prajwal-56/github.io/)"""


    await update.message.reply_text(text=text, parse_mode=ParseMode.MARKDOWN_V2)

async def github(update: Update, context: ContextTypes.DEFAULT_TYPE):

    await update.message.reply_text("https://github.com/prajwal-56/dumbLM")

async def dev(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("tell the guy who built me how stupid this is : @prawmathean ")

async def dumbLM(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:

    prompt = update.message.text
    response = reply(prompt)

    await update.message.reply_text(response)
    print(f"{update.effective_chat.id} , {update.effective_user.username} , {update.effective_user.first_name} {update.effective_user.last_name} Used dumblm ")
    print(f"        Prompt : {prompt}")



if __name__ == "__main__":
    app = ApplicationBuilder().token(BOT_TOKEN).build()

    app.add_handler(TypeHandler(Update, log), group=1)

    app.add_handler(CommandHandler("start" , start))
    app.add_handler(CommandHandler("github" , github))
    app.add_handler(CommandHandler("dev" , dev))
    app.add_handler(MessageHandler(filters.ALL & ~filters.COMMAND, dumbLM))    


    print(f"the bot's polling...")
    app.run_polling()
