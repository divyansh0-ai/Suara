# Suara

Language models for Indonesia's regional languages, built with the people who
speak them.

Most AI models handle Javanese, Sundanese and Indonesia's other regional
languages far worse than Bahasa Indonesia, and their speakers are rarely asked
to help. Suara is an early prototype of a different way: speakers contribute
sentences, decide how each one may be used, can take it back at any time, and
see the results in public.

**Live site:** LIVE_URL

## What works today

- **Contribute:** translate a short Indonesian sentence into one of 10 regional
  languages (the same 10 as the NusaX dataset), or write your own sentence.
- **Consent per sentence:** contributors choose training, publishing, or both,
  and pick an open license for publishing.
- **Withdraw:** every sentence gets a one-time code. Entering it deletes the
  sentence. Only a hash of the code is stored.
- **Public progress:** counts per language on the home page and at `/api/stats`.
  Sentences themselves are never listed on the site.
- **Consented export:** `/admin/export?kind=train` or `kind=public` returns only
  sentences with that consent, as JSON Lines, for the project maintainer.
- **Model scores:** `/scores` shows how a small open model handles Indonesian,
  Javanese and Sundanese, using the scripts in `research/`.

## Model experiment (research/)

`research/eval_bpc.py` scores Qwen2.5-0.5B (Apache-2.0) on the same 400 NusaX
sentences in Indonesian, Javanese and Sundanese, in bits per character (lower is
better). `research/finetune_lora.py` trains a small LoRA adapter on about 600
Javanese sentences and the eval runs again. Run both on a free Colab T4 GPU:

    !git clone https://github.com/divyansh0-ai/Suara
    %cd Suara/research
    !pip install -q peft
    !python eval_bpc.py
    !python finetune_lora.py --lang jav
    !python eval_bpc.py --adapter results/lora-jav

Then copy the numbers into `scores.json` and set `"measured": true`.

## Run locally

    pip install -r requirements.txt
    python app.py            # SQLite, at http://127.0.0.1:5000

Set `DATABASE_URL` to a Postgres connection string to use Postgres instead.

## Deploy

`render.yaml` sets up a free Render web service and a free Postgres database.
Free web services sleep after 15 minutes without visits, so the first visit can
be slow. Render's free Postgres expires 30 days after creation, so export the
data before then or move to a paid or other database.

## Limits

- An early prototype by one student builder. No outside contributors yet.
- The Indonesian prompt sentences should be checked by native speakers.
- Bits per character measures how well a model predicts text, not whether it
  understands it. Speakers still need to judge real outputs.
- Next: speakers rating model outputs, more languages, combining language
  adapters into one model, and grouping proposals by topic across languages.

## Credits and licenses

- Code: Apache-2.0 (see LICENSE).
- [NusaX](https://github.com/IndoNLP/nusax) by Winata et al., EACL 2023,
  CC-BY-SA 4.0, used for evaluation and downloaded at run time.
- [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), Apache-2.0.
