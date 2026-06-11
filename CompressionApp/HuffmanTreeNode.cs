

using System.Collections;

public class HuffmanTreeNode
{
    public char? Representation { get; private set; }
    public HuffmanTreeNode? child0;
    public HuffmanTreeNode? child1;

    private HuffmanTreeNode(ReadOnlyMemory<char> rep)
    {
        Representation = rep.Span[0];
    }


 
    public HuffmanTreeNode(ReadOnlyMemory<char> canonEncoding, int currentDepth)
    {
        //canon encoding comes in as a list of characters ordered as most frequent first
        //newline is clipped beforehand
        //canonEncoding.Length represents how many chars are left to be branched to
        //LLM: use spans instead cause why not i guess
        if (canonEncoding.Length == 1)
        {
            Representation = canonEncoding.Span[0]; 
            //Console.WriteLine($"Created leaf at depth {currentDepth} with rep {Representation}");
        }
        else if (canonEncoding.Length == 2) 
        {
            child0 = new (canonEncoding.Slice(0, 1));
            //Console.WriteLine($"Created leaf at depth {currentDepth + 1} with rep {canonEncoding.Slice(0, 1)}");
            child1 = new (canonEncoding.Slice(1, 1));
            //Console.WriteLine($"Created leaf at depth {currentDepth + 1} with rep {canonEncoding.Slice(1, 1)}");
        }
        else
        {
            int splitIndex;
            if (currentDepth < 3) {
                splitIndex = Math.Max(1, canonEncoding.Length / 4);
            }
            else if (currentDepth < 7) {
                splitIndex = Math.Max(1, canonEncoding.Length / 3);
            }
            else {
                splitIndex = Math.Max(1, canonEncoding.Length / 2);
            }

            child0 = new (canonEncoding.Slice(0, splitIndex), currentDepth + 1);
            child1 = new (canonEncoding.Slice(splitIndex), currentDepth + 1);
        }

    }
    public char DecodeNext(BitArray encoded, ref int bitsTaken)
    {
        return DecodeNext(encoded, 0, ref bitsTaken);
    }
    public char DecodeNext(BitArray encoded, int currentIndex, ref int bitsTaken)
    {
        if (Representation != null)
        {
            bitsTaken = currentIndex;
            return (char)Representation;
        }
        if (encoded[currentIndex])
        {
            char? c = child1!.DecodeNext(encoded, currentIndex + 1, ref bitsTaken);
            if (c != null) return (char)c;
        }
        else
        {
            char? c = child0!.DecodeNext(encoded, currentIndex + 1, ref bitsTaken);
            if (c != null) return (char)c;
        }
        throw new Exception("Bad state in decoding reached :(");
    }

    public UInt32? GetEncoding(char c, UInt32 path)
    {
        if (Representation == c)
        {
            return path;
        }

        UInt32? res;
        if (child0 != null)
        {
            res = child0.GetEncoding(c, path << 1);
            if (res != null)
            {
                return res;
            }
        }
        if (child1 != null)
        {
            res = child1.GetEncoding(c, (path << 1) | 1);
            if (res != null)
            {
                return res;
            }
        }
        return null;
    }
}