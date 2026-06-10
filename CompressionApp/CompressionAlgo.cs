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
    LLamaContext context;
    InferenceParams inferenceParams = new InferenceParams()
    {
        MaxTokens = 1,   
        SamplingPipeline = new DefaultSamplingPipeline
        {
            Temperature = 0.0f,
            TopP = 1.0f 
        }
    };

    public CompressionAlgo(string modelPath)
    {
        NativeLogConfig.llama_log_set((level, message) => { });
        var parameters = new ModelParams(modelPath)
        {
            ContextSize = 128,
            GpuLayerCount = 0   // Set to a higher number to offload to GPU if available
        };
        model = LLamaWeights.LoadFromFile(parameters);
        context = model.CreateContext(parameters);
        executor = new StatelessExecutor(model, parameters);
    }


    public async Task<string> EncodeString(string str) {
        int inferCount = 0;
        string encodedText = str.Substring(0,1);

        string failedText = str.Substring(0,1);

        int currentCharInd = 1;
        while (currentCharInd < str.Length)
        {
            Console.WriteLine($"{(float)currentCharInd / (float)str.Length * 100}% done");
            IAsyncEnumerable<string> strings = executor.InferAsync(encodedText, inferenceParams);
            
            string? s = await strings.FirstOrDefaultAsync();
            if (!string.IsNullOrEmpty(s) && (s.Length + currentCharInd <= str.Length) &&
            s == str.Substring(currentCharInd, s.Length))
            {
                //mark inference
                currentCharInd += s.Length;
                encodedText += (char)0x16;
                inferCount++;
                continue;
            }
            else
            {
                //default encoding for a char
                string next = str.Substring(currentCharInd,1);
                encodedText += next;
                currentCharInd++;

                failedText += next;
            }

        }
        string canonEncoding = HuffmanCode.GetCanonEncoding(failedText);
        HuffmanCode huffman = new(canonEncoding);
        Console.WriteLine($"Huffman header: {canonEncoding}");

        BitArray bitArr = new(failedText.Length * 8 + inferCount);

        int bitArrInd = 0;
        foreach (char s in encodedText) {
            if (s == 0x16) {
                bitArr[bitArrInd] = false;
                bitArrInd++;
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
                IAsyncEnumerable<string> strings = executor.InferAsync(decodedText, inferenceParams);
                string? s = await strings.FirstOrDefaultAsync();
                decodedText += s;
                bitArrInd++;
            }
        }

        return decodedText;
    }
}