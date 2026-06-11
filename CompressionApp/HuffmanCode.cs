using System.Collections;

public class HuffmanCode
{
    //Note that 0 is used to represent an llm inferred token so all else start with 1
    HuffmanTreeNode top1;

    public HuffmanCode(string canonEncoding)
    {
        Console.WriteLine($"Creating huffman tree with {canonEncoding}");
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
        bitsTaken -= startIndex;
        return result;
    }

    /// <summary>
    /// Gets a string representing the canonical huffman encoding 
    /// of a given string of text (text gives the probabilities for the encoding)
    /// </summary>
    public static string GetCanonEncoding(string text)
    {
        var freqs = new Dictionary<char, int>();
        foreach (char c in text)
        {
            if (!freqs.ContainsKey(c))
            {
                freqs[c] = 0;
            }
            freqs[c]++;
        }
        //LLM: sort freqs (I had my own, worse implementation previously)
        var sorted = freqs
        .Select(kvp => (cnt: kvp.Value, rep: kvp.Key))
        .OrderByDescending(t => t.cnt)
        .ThenBy(t => t.rep) // Tie-breaker: sort by character ascending
        .Select(t => t.rep)
        .ToArray();

        return new string(sorted) + '\n';
        //the representation of chars is given in order in the top of the file as a string
        //their encoding is implied by the ordering of their representations in the header
    }


}