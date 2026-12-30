using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Tune.ContextToWeights;
using Xunit;

namespace Glacier.Tune.Tests;

public sealed class GarageS3AdapterCacheTests
{
    private sealed class InMemoryS3Handler : HttpMessageHandler
    {
        public readonly ConcurrentDictionary<string, byte[]> Store = new(StringComparer.Ordinal);
        public string? LastAuthHeader;

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            if (request.Headers.TryGetValues("Authorization", out var vals))
            {
                foreach (var v in vals) LastAuthHeader = v;
            }

            string key = request.RequestUri!.AbsolutePath;
            if (request.Method == HttpMethod.Put)
            {
                byte[] body = request.Content is not null
                    ? await request.Content.ReadAsByteArrayAsync(cancellationToken)
                    : [];
                Store[key] = body;
                return new HttpResponseMessage(HttpStatusCode.OK);
            }
            if (request.Method == HttpMethod.Head)
            {
                return new HttpResponseMessage(Store.ContainsKey(key) ? HttpStatusCode.OK : HttpStatusCode.NotFound);
            }
            if (request.Method == HttpMethod.Get)
            {
                if (!Store.TryGetValue(key, out byte[]? body))
                    return new HttpResponseMessage(HttpStatusCode.NotFound);
                return new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(body) };
            }
            return new HttpResponseMessage(HttpStatusCode.MethodNotAllowed);
        }
    }

    [Fact]
    public async Task GarageS3Cache_PutGetExists_SigV4Signing_AndTamperDetection()
    {
        using var handler = new InMemoryS3Handler();
        var options = new GarageS3CacheOptions
        {
            Endpoint = "https://models.glaciersoftware.dev",
            Bucket = "glacier-repo-loras",
            Region = "garage",
            AccessKeyId = "test-key-id",
            SecretAccessKey = "test-secret-placeholder"
        };
        using var cache = new GarageS3AdapterCache(options, handler);

        string cacheKey = GarageS3AdapterCache.ComputeCacheKey("qwen4-35b-a3b", "deadbeef0123");
        Assert.False(await cache.ExistsAsync(cacheKey));
        Assert.Null(await cache.TryGetAsync(cacheKey));

        byte[] payload = [0x4C, 0x4F, 0x52, 0x41, 1, 2, 3, 4];
        var manifest = new CachedAdapterManifest
        {
            CacheKey = cacheKey,
            BaseModelId = "qwen4-35b-a3b",
            BaseModelSha256 = "base-sha",
            RepoCommitSha = "deadbeef0123",
            Rank = 8,
            Alpha = 16f,
            BpbGain = 0.05,
            GeneralCodingAccuracyDelta = 0.005,
            CreatedAtUtc = DateTimeOffset.UtcNow.ToString("O")
        };

        await cache.PutAsync(manifest, payload);
        Assert.NotNull(handler.LastAuthHeader);
        Assert.StartsWith("AWS4-HMAC-SHA256 Credential=test-key-id/", handler.LastAuthHeader);
        Assert.True(await cache.ExistsAsync(cacheKey));

        var fetched = await cache.TryGetAsync(cacheKey);
        Assert.NotNull(fetched);
        Assert.Equal(payload, fetched!.AdapterBytes);
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(payload)), fetched.Manifest.AdapterSha256);

        // Tamper with stored bytes -> SHA-256 verification fails closed
        string binPath = $"/glacier-repo-loras/{cache.GetAdapterObjectKey(cacheKey)}";
        handler.Store[binPath][0] ^= 0xFF;
        await Assert.ThrowsAsync<InvalidDataException>(() => cache.TryGetAsync(cacheKey));
    }

    [Fact]
    public async Task LocalDiskAdapterCache_RoundTripsSafely()
    {
        string dir = Directory.CreateTempSubdirectory("glacier_disk_cache_").FullName;
        try
        {
            var cache = new LocalDiskAdapterCache(dir);
            string key = GarageS3AdapterCache.ComputeCacheKey("model-x", "commit-y");
            byte[] data = [10, 20, 30, 40];
            var man = new CachedAdapterManifest { CacheKey = key, BaseModelId = "model-x", RepoCommitSha = "commit-y", Rank = 8, Alpha = 16f };

            await cache.PutAsync(man, data);
            Assert.True(await cache.ExistsAsync(key));
            var got = await cache.TryGetAsync(key);
            Assert.NotNull(got);
            Assert.Equal(data, got!.AdapterBytes);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
