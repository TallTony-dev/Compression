

using System.Collections;

public class HuffmanCode
{
    //Note that 0 is used to represent an llm inferred token so all else start with 1
    HuffmanTreeNode top1;

    public HuffmanCode(string canonEncoding)
    {
        canonEncoding = canonEncoding.TrimEnd('\n');
        top1 = new HuffmanTreeNode(canonEncoding.AsMemory(), 1);
    }

    public UInt32 GetHuffmanEncoding(char c)
    {
        Console.WriteLine($"Getting encoding for char {c}");
        UInt32 encoding = (UInt32)top1.GetEncoding(c, 1)!;
        Console.WriteLine($"Found encoding as {Convert.ToString(encoding, 2)}");
        return encoding;
    }


    public char DecodeNext(BitArray encoded, int startIndex, out int bitsTaken)
    {
        bitsTaken = startIndex;
        char result = top1.DecodeNext(encoded, startIndex, ref bitsTaken);
        bitsTaken -= startIndex; // Calculate actual bits consumed
        return result;
    }

    /// <summary>
    /// Gets a string representing the canonical huffman encoding 
    /// of a given string of text (text gives the probabilities for the encoding)
    /// </summary>
    public static string GetCanonEncoding(string text)
    {
        int[] freqs = new int[128];
        foreach (char c in text)
        {
            if (c < 128) freqs[c]++;
        }
        //LLM: sort freqs (I had my own, worse implementation previously)
        var sorted = freqs
            .Select((cnt, index) => (cnt, rep: (char)index))
            .Where(t => t.cnt > 0)
            .OrderByDescending(t => t.cnt)
            .ThenBy(t => t.rep) // Tie-breaker: sort by character ascending
            .Select(t => t.rep).ToArray();

        return new string(sorted) + '\n';
        //the representation of chars is given in order in the top of the file as a string
        //their encoding is implied by the ordering of their representations in the header
    }


}