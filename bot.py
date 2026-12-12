from telegram import Update
from telegram.ext import ApplicationBuilder,CommandHandler, ContextTypes, MessageHandler, filters
from telegram.constants import ParseMode
from dotenv import load_dotenv
from dumbLM_tg import reply
import os

# for BOT_TOKEN
load_dotenv()
BOT_TOKEN=os.getenv("BOT_TOKEN")

if not BOT_TOKEN:
    print("BOT_TOKEN isn't configured on env. create an .env and paste your BOT_TOKEN there")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    text = """
Hey, I'm *dumbLM*\\.

A small language model trained on _Friends_ \\(TV show\\) transcripts\\.

*To talk with me, just type smth and send\\!*

>Made by [P](https://github.io)"""


    await update.message.reply_text(text=text, parse_mode=ParseMode.MARKDOWN_V2)

async def dumbLM(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:

    prompt = update.message.text
    response = reply(prompt)

    await update.message.reply_text(response)
    print(f"{update.effective_chat.id} , {update.effective_user.username} , {update.effective_user.first_name} {update.effective_user.last_name} Used dumblm ")
    print(f"        Prompt : {prompt}")


if __name__ == "__main__":
    app = ApplicationBuilder().token("9132283551:AAHCZuQp_ZTEwCvhfz2SDjPrp-kB3CPyG3A").build()
    app.add_handler(CommandHandler("start" , start))
    app.add_handler(MessageHandler(filters.ALL & ~filters.COMMAND, dumbLM))    


    print(f"the bot's polling...")
    app.run_polling()
