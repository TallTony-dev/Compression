using System.Threading.Tasks;
using LLama;
using LLama.Common;
using LLama.Sampling;
using LLama.Native;
using System.Text;
using System.Collections;
using LLama.Batched;

public class CompressionAlgo
{
    StatelessExecutor executor;
    LLamaWeights model;
    BatchedExecutor batchedExecutor;
    InferenceParams inferenceParams = new InferenceParams()
    {
        MaxTokens = 1,   
        SamplingPipeline = new DefaultSamplingPipeline
        {
            Temperature = 0.0f,
            TopP = 1.0f 
        }
    };
    ModelParams parameters;

    public CompressionAlgo(string modelPath)
    {
        NativeLogConfig.llama_log_set((level, message) => { });
        parameters = new ModelParams(modelPath)
        {
            ContextSize = 128,
            GpuLayerCount = 0   // Set to a higher number to offload to GPU if available
        };
        model = LLamaWeights.LoadFromFile(parameters);
        executor = new StatelessExecutor(model, parameters);
        batchedExecutor = new BatchedExecutor(model, parameters);
    }


    private async Task<List<string>> GetNextToken(string str, bool logging = false)
    {
        if (str.Length > 128)
        {
            str = str.Substring(str.Length - 128);
        }
        var context = model.CreateContext(parameters);
        var tokens = context.Tokenize(str, addBos: true);

        var batch = new LLamaBatch();

        for (int i = 0; i < tokens.Length; i++)
        {
            bool isLastToken = (i == tokens.Length - 1);
            batch.Add(tokens[i], i, LLamaSeqId.Zero, isLastToken);
        }
        context.NativeHandle.Decode(batch);

        var logits = context.NativeHandle.GetLogitsIth(batch.TokenCount - 1);

        var tokenDataArray = LLamaTokenDataArray.Create(logits);
        tokenDataArray.Softmax();
        //tokenDataArray.Data.Span.Sort((a, b) => b.Probability.CompareTo(a.Probability));
        //string s = (tokenDataArray.Data.Span[0].ID);

        //LLM: test logging for now
        //TODO: remove
        if (logging) Console.WriteLine($"Top 5 predicted next tokens for: \"{str}\"");
        if (logging) Console.WriteLine(new string('-', 60));
        StreamingTokenDecoder decoder = new(context);

        List<string> candidateStrings = new(4);
        for (int i = 0; i < 4; i++)
        {
            var candidate = tokenDataArray.Data.Span[i];
            
            decoder.Add(candidate.ID);
            string tokenStr = decoder.Read();
            candidateStrings.Add(tokenStr);
            if (logging) Console.WriteLine($"Token: '{tokenStr}' (ID: {candidate.ID}) - Probability: {candidate.Probability:P4}");
        }
        return candidateStrings;
    }

    public async Task<string> EncodeString(string str) {
        int inferCount = 0;
        string encodedText = str.Substring(0,1);
        string textSeen = str.Substring(0,1);
        string failedText = str.Substring(0,1);

        int currentCharInd = 1;
        while (currentCharInd < str.Length)
        {
            Console.WriteLine($"{(float)currentCharInd / (float)str.Length * 100}% done");
            
            List<string> candidateStrings = await GetNextToken(textSeen);

            string? match;
            if ((match = candidateStrings.Find(t => t.Length + currentCharInd <= str.Length && 
            t.Length > 0 &&
            t == str.Substring(currentCharInd, t.Length))) != null)
            {
                //mark successful inference
                currentCharInd += match.Length;
                encodedText += (char)(0x1C + candidateStrings.IndexOf(match));
                inferCount++;
                textSeen += match;
                continue;
            }
            else
            {
                //default encoding for a char
                string next = str.Substring(currentCharInd,1);
                encodedText += next;
                textSeen += next;
                currentCharInd++;
                
                failedText += next;
            }

        }
        Console.WriteLine($"Failed: {failedText}");
        string canonEncoding = HuffmanCode.GetCanonEncoding(failedText);
        HuffmanCode huffman = new(canonEncoding);
        Console.WriteLine($"Huffman header: {canonEncoding}");

        BitArray bitArr = new(failedText.Length * 8 + inferCount);

        int bitArrInd = 0;
        foreach (char s in encodedText) {
            if (s >= 0x1C && s <= 0x1F) {
                char predIndex = (char)(s - 0x1C); //0,1,2,3
                //000 encodes first, 001 second, 010 third, 011 fourth
                bitArr[bitArrInd] = false;
                bitArr[bitArrInd + 1] = (predIndex & 2) != 0;
                bitArr[bitArrInd + 2] = (predIndex & 1) != 0;
                bitArrInd += 3;
            }
            else {
                UInt32 u = huffman.GetHuffmanEncoding(s);
                //LLM: clean up this logic a little bit
                int bitsCount = 0;
                UInt32 temp = u;
                while (temp > 0) { temp >>= 1; bitsCount++; }
                for (int i = bitsCount - 1; i >= 0; i--) {
                    bitArr[bitArrInd] = ((u >> i) & 1) == 1;
                    bitArrInd++;
                }
            }
        }
        byte[] bytes = new byte[(bitArrInd + 7) / 8];

        //LLM: properly copy bitarray to byte array
        for (int i = 0; i < bitArrInd; i++)
        {
            bool bitValue = bitArr[i];
            if (bitValue)
            {
                int targetByteIndex = i / 8;
                int targetBitIndex = i % 8;
                bytes[targetByteIndex] |= (byte)(1 << targetBitIndex);
            }
        }

        float compressionRatio = (float)bytes.Length / (float)str.Length;
        float compRatioHeader = (float)(bytes.Length + canonEncoding.Length) / (float)str.Length;
        string encodedBase64 = Convert.ToBase64String(bytes);

        Console.WriteLine($"Failed to predict: {failedText}");
        Console.WriteLine($"Successfuly predicted {inferCount} tokens");
        Console.WriteLine($"Encoded: header: {canonEncoding}content: {encodedBase64}");
        Console.WriteLine($"Compression percentage without header: {compressionRatio * 100}%");
        Console.WriteLine($"Compression percentage with header: {compRatioHeader * 100}%");
        // await foreach (var text in executor.InferAsync(str, inferenceParams))
        // {
        //     Console.WriteLine(text);
            
        // }
        //append the amount of bits that are actualy important in the last byte/char in base64
        return canonEncoding + (bitArrInd % 8).ToString() + "|" + encodedBase64;
    }

    public async Task<string> Decode(string text)
    {
        Console.WriteLine($"Decoding {text}");
        string decodedText = "";
        
        int headerEndIndex = text.IndexOf('\n');
        string header = text.Substring(0, headerEndIndex);
        HuffmanCode code = new (header);
        
        //strip header off, including the newline character
        text = text.Substring(headerEndIndex + 1);

        int pipeIndex = text.IndexOf('|');
        int sig = int.Parse(text.Substring(0, pipeIndex));
        //get how many bits in the last base64 char are relevant
        text = text.Substring(pipeIndex + 1);

        BitArray bits = new(Convert.FromBase64String(text));
        int limit = bits.Length - (8 - sig);
        int bitArrInd = 0;

        while (bitArrInd < limit) {
            if (bits[bitArrInd]) {
                //if its a one at the start
                decodedText += code.DecodeNext(bits, bitArrInd + 1, out int bitsTaken);
                bitArrInd += 1 + bitsTaken;
            }
            else {
                //if its a zero, then infer
                List<string> options = await GetNextToken(decodedText);
                int ind = 0;
                if (bits[bitArrInd + 1])
                {
                    ind += 2;
                }
                if (bits[bitArrInd + 2])
                {
                    ind += 1;
                }
                decodedText += options[ind];
                bitArrInd += 3;
            }
        }

        return decodedText;
    }
}