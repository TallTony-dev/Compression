using System.Threading.Tasks;
using LLama;
using LLama.Common;
using LLama.Sampling;
using LLama.Native;
using System.Text;
using System.Collections;
using System.IO.Compression;

public class Program
{

    public static async Task Main()
    {
        //if u wanna use this then just change these to be your local paths
        //string modelPath = @"/Users/tonyabbass/Projects/Compression/CompressionApp/models/smollm2-360m.gguf";
        string modelPath = @"/Users/tonyabbass/Projects/Compression/CompressionApp/models/all-MiniLM-L6-v2-ggml-model-f16.gguf";
        CompressionAlgo algo = new(modelPath);

        string? prompt;
        while ((prompt = Console.ReadLine()) != "end") {
            if (prompt is null) continue;
            string encoded = await algo.EncodeString(prompt);
            Console.WriteLine($"Decoded: {await algo.Decode(encoded)}");

            //LLM: do brotli to compare
            byte[] inputBytes = Encoding.UTF8.GetBytes(prompt);

            using (var outputStream = new MemoryStream())
            {
                BrotliCompressionOptions options = new();
                options.Quality = (int)CompressionLevel.SmallestSize;
                using (var brotliStream = new BrotliStream(outputStream, options))
                {
                    brotliStream.Write(inputBytes, 0, inputBytes.Length);
                }

                Console.WriteLine($"Brotli text compression: {(float)outputStream.ToArray().Length / (float)prompt.Length * 100}%");
            }
        }

    }

}
