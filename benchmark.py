"""Token Tax Benchmark: Ge'ez BPE v2 (Amharic & Tigrigna) vs GPT-4 (cl100k_base)."""

from pathlib import Path

from tokenizer import Tokenizer

try:
    import tiktoken
    gpt4 = tiktoken.get_encoding("cl100k_base")
except Exception:
    gpt4 = None


def count_words(text: str) -> int:
    return len(text.replace("፡", " ").split())


def main():
    model_path = Path(__file__).resolve().parent / "data" / "ethiopic_bpe.model"
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return

    tok = Tokenizer()
    tok.load(model_path)

    cases = [
        ("Amharic News & Economy", "በኢትዮጵያ የግብርና እና የቴክኖሎጂ ዘርፎች ምርታማነትን ለማሳደግ አዳዲስ መርሃ ግብሮች ተግባራዊ እየተደረጉ ይገኛሉ።"),
        ("Tigrigna Everyday", "ሰላም ከመይ ኣለኻ? ደሓን ዲኻ? ኩሉ ነገር ጽቡቕ ድዩ ዘሎ?"),
        ("Amharic Everyday / Tech", "ሰላም እንዴት ነህ? ዛሬ ስለ ሰው ሰራሽ አስተውሎት እና የቋንቋ ሞዴሎች አሰራር እንወያያለን።"),
        ("Tigrigna News", "ኣብ ዝተፈላለያ ሃገራት ኤውሮጳ ዝርከቡ ሰራሕተኛታት ሰላማዊ ሰልፊ ኣካይዶም።"),
        ("Amharic Legal / Formal", "ፍርድ ቤቱ ጉዳዩን በጥልቀት መርምሮ ፍትሃዊ ውሳኔ ለመስጠት ቀጠሮ መያዙን በይፋ አስታውቋል።"),
        ("Tigrigna Literature", "ሓደ ቆልዓ ብዓዲ ይዓቢ፡ ንጽባሕ ዝኸውን ሰብ ድማ ብትምህርቲ ይስራሕ። እዚ ናይ ኣቦታትና ጥንታዊ ምኽሪ እዩ።"),
        ("Tigrigna Science & Tech", "ቴክኖሎጂን ኮምፒተርን ኣብ ዘመናዊ ዓለም ዓቢ ለውጢ ኣምጺኦም ኣለዉ። ሰብ-ሰራሕ ብልሒ ድማ ንህይወት ደቂ ሰባት ይቕይሮ ኣሎ።"),
        ("Tigrigna Legal / Formal", "ቤት ፍርዲ ነቲ ጉዳይ ብዕቱብ መርሚሩ ፍትሓዊ ውሳነ ክህብ ምዃኑ ብዕሊ ኣፍሊጡ ኣሎ።"),
        ("Tigrigna Discourse", "እቲ ናይ መወዳእታን ዝበለጸን ናይ ግዳም ክብሪ ናይ ኣምላኽ ኣብ ናይ ፍጥረታቱ ምሉእ ሓጐስ እዩ እሞ እቲ ናይ ግዳማዊ ክብሪ ምሉእ ብምሉእ ናይ ኣምላኽ ኢዩ።"),
        ("English Reference", "Workers across various European countries held peaceful demonstrations today."),
    ]

    print(f"Ours: Ge'ez BPE v2 (vocab={len(tok.vocabs):,}) | GPT-4: {'cl100k_base (100,277)' if gpt4 else 'unavailable'}\n")
    print(f"{'Domain':<24} | {'Bytes':>5} | {'Words':>5} | {'Ours':>5} | {'GPT-4':>5} | {'B/Tok':>6} | {'Tax':>6}")
    print("-" * 74)

    tot_bytes = tot_words = tot_ours = tot_gpt4 = 0
    for domain, text in cases:
        n_bytes = len(text.encode("utf-8"))
        n_words = count_words(text)
        n_ours = len(tok.encode(text))
        tot_bytes += n_bytes
        tot_words += n_words
        tot_ours += n_ours

        if gpt4:
            n_gpt4 = len(gpt4.encode(text))
            tot_gpt4 += n_gpt4
            gpt4_s, tax_s = str(n_gpt4), f"{n_gpt4 / n_ours:.2f}x"
        else:
            gpt4_s = tax_s = "N/A"

        print(f"{domain:<24} | {n_bytes:>5} | {n_words:>5} | {n_ours:>5} | {gpt4_s:>5} | {n_bytes / n_ours:>5.2f}x | {tax_s:>6}")

    print("-" * 74)
    print(f"Summary: {tot_bytes:,} bytes | {tot_words} words | {tot_ours} tokens | {tot_bytes / tot_ours:.2f} B/tok | {tot_ours / tot_words:.2f} tok/word")
    if gpt4 and tot_gpt4:
        print(f"GPT-4  : {tot_gpt4} tokens | {tot_bytes / tot_gpt4:.2f} B/tok | {tot_gpt4 / tot_words:.2f} tok/word")
        print(f"Tax    : {tot_gpt4 / tot_ours:.2f}x more tokens ({(1 - tot_ours / tot_gpt4) * 100:.1f}% savings)")


if __name__ == "__main__":
    main()
