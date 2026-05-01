import aiohttp
import asyncio

# ---- CORRECT PORTS ----
ports = ['5000', '5001', '5500']   # GPT2, LSTM, RoBERT

BASE_URL = 'http://127.0.0.1:'
ROUTE = '/predict'


async def predict_from_server(text):

    total = 0
    valid_models = 0

    data = {'text': text}

    async with aiohttp.ClientSession() as session:

        for port in ports:
            url = BASE_URL + port + ROUTE

            try:
                async with session.post(url, data=data, timeout=20) as resp:
                    label = await resp.text()
                    label = label.strip()

                    print(f"{url} returned -> {label}")

                    # ✅ SAFE CHECK
                    if label.isdigit():
                        total += int(label)
                        valid_models += 1
                    else:
                        print(f"⚠️ Invalid response ignored from {url}")

            except Exception as e:
                print(f"⚠️ Server error {url}:", e)

    # ---- FINAL SAFETY ----
    if valid_models == 0:
        return 0

    # Majority Voting
    return 1 if total >= (valid_models / 2) else 0
