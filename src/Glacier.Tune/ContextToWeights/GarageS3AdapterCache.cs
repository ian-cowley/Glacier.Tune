namespace Glacier.Tune.ContextToWeights;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Persisted metadata manifest accompanying every cached Repo-to-LoRA adapter in Pillar 22 Garage S3.
/// </summary>
public sealed class CachedAdapterManifest
{
    [JsonPropertyName("cache_key")] public string CacheKey { get; set; } = string.Empty;
    [JsonPropertyName("base_model_id")] public string BaseModelId { get; set; } = string.Empty;
    [JsonPropertyName("base_model_sha256")] public string BaseModelSha256 { get; set; } = string.Empty;
    [JsonPropertyName("repo_commit_sha")] public string RepoCommitSha { get; set; } = string.Empty;
    [JsonPropertyName("corpus_sha256")] public string CorpusSha256 { get; set; } = string.Empty;
    [JsonPropertyName("rank")] public int Rank { get; set; }
    [JsonPropertyName("alpha")] public float Alpha { get; set; }
    [JsonPropertyName("byte_size")] public long ByteSize { get; set; }
    [JsonPropertyName("adapter_sha256")] public string AdapterSha256 { get; set; } = string.Empty;
    [JsonPropertyName("bpb_gain")] public double BpbGain { get; set; }
    [JsonPropertyName("anchor_bpb_delta")] public double AnchorBpbDelta { get; set; }
    [JsonPropertyName("general_coding_accuracy_delta")] public double GeneralCodingAccuracyDelta { get; set; }
    [JsonPropertyName("created_at_utc")] public string CreatedAtUtc { get; set; } = string.Empty;
}

[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(CachedAdapterManifest))]
public partial class AdapterCacheJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Retrieved cache entry containing validated adapter bytes and its manifest.
/// </summary>
public sealed record CachedAdapterArtifact(CachedAdapterManifest Manifest, byte[] AdapterBytes);

/// <summary>
/// Contract for Pillar 22 Sovereign Vault adapter caching (Garage S3 or local disk).
/// </summary>
public interface IAdapterArtifactCache
{
    Task<CachedAdapterArtifact?> TryGetAsync(string cacheKey, CancellationToken ct = default);
    Task PutAsync(CachedAdapterManifest manifest, byte[] adapterBytes, CancellationToken ct = default);
    Task<bool> ExistsAsync(string cacheKey, CancellationToken ct = default);
}

/// <summary>
/// Configuration for Pillar 22 Garage S3 adapter caching (<c>models.glaciersoftware.dev</c>).
/// Zero credentials are hardcoded; values are loaded strictly from environment variables or caller options.
/// </summary>
public sealed class GarageS3CacheOptions
{
    public const string DefaultEndpoint = "https://models.glaciersoftware.dev";
    public const string DefaultBucket = "glacier-repo-loras";
    public const string DefaultRegion = "garage";

    public string Endpoint { get; set; } = DefaultEndpoint;
    public string Bucket { get; set; } = DefaultBucket;
    public string Region { get; set; } = DefaultRegion;
    public string? AccessKeyId { get; set; }
    public string? SecretAccessKey { get; set; }
    public string KeyPrefix { get; set; } = "adapters";

    /// <summary>
    /// Loads Garage S3 endpoint and credentials exclusively from environment variables:
    /// <c>GLACIER_S3_ENDPOINT</c>, <c>GLACIER_S3_BUCKET</c>, <c>GLACIER_S3_REGION</c>,
    /// <c>GLACIER_S3_ACCESS_KEY_ID</c>, <c>GLACIER_S3_SECRET_ACCESS_KEY</c>.
    /// </summary>
    public static GarageS3CacheOptions FromEnvironment() => new()
    {
        Endpoint = Environment.GetEnvironmentVariable("GLACIER_S3_ENDPOINT") is { Length: > 0 } ep ? ep : DefaultEndpoint,
        Bucket = Environment.GetEnvironmentVariable("GLACIER_S3_BUCKET") is { Length: > 0 } b ? b : DefaultBucket,
        Region = Environment.GetEnvironmentVariable("GLACIER_S3_REGION") is { Length: > 0 } r ? r : DefaultRegion,
        AccessKeyId = Environment.GetEnvironmentVariable("GLACIER_S3_ACCESS_KEY_ID"),
        SecretAccessKey = Environment.GetEnvironmentVariable("GLACIER_S3_SECRET_ACCESS_KEY")
    };
}

/// <summary>
/// Native-AOT Garage S3 HTTP client (AWS SigV4 signed) implementing Pillar 22's bucket contract.
/// Supports injectable <see cref="HttpMessageHandler"/> for fully offline unit testing.
/// </summary>
public sealed class GarageS3AdapterCache : IAdapterArtifactCache, IDisposable
{
    private readonly GarageS3CacheOptions _options;
    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly Uri _baseUri;

    public GarageS3CacheOptions Options => _options;

    public GarageS3AdapterCache(GarageS3CacheOptions options, HttpMessageHandler? handler = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(options.Endpoint))
            throw new ArgumentException("S3 endpoint is required.", nameof(options));
        if (string.IsNullOrWhiteSpace(options.Bucket))
            throw new ArgumentException("S3 bucket is required.", nameof(options));

        _options = options;
        _baseUri = new Uri(options.Endpoint.TrimEnd('/') + "/");
        _ownsHttp = handler is null;
        _http = handler is null ? new HttpClient() : new HttpClient(handler, disposeHandler: false);
    }

    public string GetAdapterObjectKey(string cacheKey) => $"{_options.KeyPrefix.Trim('/')}/{cacheKey}/adapter_model.bin";
    public string GetManifestObjectKey(string cacheKey) => $"{_options.KeyPrefix.Trim('/')}/{cacheKey}/manifest.json";

    public async Task<bool> ExistsAsync(string cacheKey, CancellationToken ct = default)
    {
        ValidateCacheKey(cacheKey);
        using var req = CreateSignedRequest(HttpMethod.Head, GetManifestObjectKey(cacheKey), ReadOnlySpan<byte>.Empty, null);
        using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
        if (resp.StatusCode == HttpStatusCode.NotFound) return false;
        resp.EnsureSuccessStatusCode();
        return true;
    }

    public async Task<CachedAdapterArtifact?> TryGetAsync(string cacheKey, CancellationToken ct = default)
    {
        ValidateCacheKey(cacheKey);
        using var manReq = CreateSignedRequest(HttpMethod.Get, GetManifestObjectKey(cacheKey), ReadOnlySpan<byte>.Empty, null);
        using var manResp = await _http.SendAsync(manReq, ct).ConfigureAwait(false);
        if (manResp.StatusCode == HttpStatusCode.NotFound) return null;
        manResp.EnsureSuccessStatusCode();

        byte[] manBytes = await manResp.Content.ReadAsByteArrayAsync(ct).ConfigureAwait(false);
        var manifest = JsonSerializer.Deserialize(manBytes, AdapterCacheJsonContext.Default.CachedAdapterManifest)
            ?? throw new InvalidDataException($"Corrupted adapter manifest JSON for cache key '{cacheKey}'.");

        using var binReq = CreateSignedRequest(HttpMethod.Get, GetAdapterObjectKey(cacheKey), ReadOnlySpan<byte>.Empty, null);
        using var binResp = await _http.SendAsync(binReq, ct).ConfigureAwait(false);
        if (binResp.StatusCode == HttpStatusCode.NotFound) return null;
        binResp.EnsureSuccessStatusCode();

        byte[] adapterBytes = await binResp.Content.ReadAsByteArrayAsync(ct).ConfigureAwait(false);
        VerifySha256(adapterBytes, manifest.AdapterSha256, cacheKey);
        return new CachedAdapterArtifact(manifest, adapterBytes);
    }

    public async Task PutAsync(CachedAdapterManifest manifest, byte[] adapterBytes, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(adapterBytes);
        ValidateCacheKey(manifest.CacheKey);

        string actualSha = Convert.ToHexStringLower(SHA256.HashData(adapterBytes));
        if (!string.IsNullOrEmpty(manifest.AdapterSha256) &&
            !string.Equals(manifest.AdapterSha256, actualSha, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException($"Manifest adapter_sha256 mismatch before upload for '{manifest.CacheKey}'.");
        }
        manifest.AdapterSha256 = actualSha;
        manifest.ByteSize = adapterBytes.LongLength;

        using (var binReq = CreateSignedRequest(HttpMethod.Put, GetAdapterObjectKey(manifest.CacheKey), adapterBytes, "application/octet-stream"))
        using (var binResp = await _http.SendAsync(binReq, ct).ConfigureAwait(false))
        {
            binResp.EnsureSuccessStatusCode();
        }

        byte[] manBytes = JsonSerializer.SerializeToUtf8Bytes(manifest, AdapterCacheJsonContext.Default.CachedAdapterManifest);
        using (var manReq = CreateSignedRequest(HttpMethod.Put, GetManifestObjectKey(manifest.CacheKey), manBytes, "application/json"))
        using (var manResp = await _http.SendAsync(manReq, ct).ConfigureAwait(false))
        {
            manResp.EnsureSuccessStatusCode();
        }
    }

    /// <summary>
    /// Creates an AWS SigV4 signed S3 HTTP request (when credentials are supplied via options/env).
    /// </summary>
    public HttpRequestMessage CreateSignedRequest(
        HttpMethod method,
        string objectKey,
        ReadOnlySpan<byte> payload,
        string? contentType,
        DateTimeOffset? timestampUtc = null)
    {
        string relativePath = $"{_options.Bucket.Trim('/')}/{objectKey.TrimStart('/')}";
        var uri = new Uri(_baseUri, relativePath);
        var req = new HttpRequestMessage(method, uri);

        if (payload.Length > 0 || method == HttpMethod.Put)
        {
            byte[] copy = payload.ToArray();
            req.Content = new ByteArrayContent(copy);
            if (!string.IsNullOrEmpty(contentType))
                req.Content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        }

        string payloadHash = Convert.ToHexStringLower(SHA256.HashData(payload));
        DateTimeOffset now = (timestampUtc ?? DateTimeOffset.UtcNow).ToUniversalTime();
        string amzDate = now.ToString("yyyyMMdd'T'HHmmss'Z'", CultureInfo.InvariantCulture);
        string dateStamp = now.ToString("yyyyMMdd", CultureInfo.InvariantCulture);

        req.Headers.TryAddWithoutValidation("x-amz-date", amzDate);
        req.Headers.TryAddWithoutValidation("x-amz-content-sha256", payloadHash);

        if (!string.IsNullOrEmpty(_options.AccessKeyId) && !string.IsNullOrEmpty(_options.SecretAccessKey))
        {
            string host = uri.IsDefaultPort ? uri.Host : $"{uri.Host}:{uri.Port}";
            string canonicalHeaders = $"host:{host}\nx-amz-content-sha256:{payloadHash}\nx-amz-date:{amzDate}\n";
            const string signedHeaders = "host;x-amz-content-sha256;x-amz-date";
            string canonicalRequest = $"{method.Method}\n/{relativePath}\n\n{canonicalHeaders}\n{signedHeaders}\n{payloadHash}";
            string canonicalHash = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(canonicalRequest)));

            string scope = $"{dateStamp}/{_options.Region}/s3/aws4_request";
            string stringToSign = $"AWS4-HMAC-SHA256\n{amzDate}\n{scope}\n{canonicalHash}";

            byte[] kDate = HmacSha256(Encoding.UTF8.GetBytes("AWS4" + _options.SecretAccessKey), dateStamp);
            byte[] kRegion = HmacSha256(kDate, _options.Region);
            byte[] kService = HmacSha256(kRegion, "s3");
            byte[] kSigning = HmacSha256(kService, "aws4_request");
            string signature = Convert.ToHexStringLower(HmacSha256(kSigning, stringToSign));

            req.Headers.TryAddWithoutValidation(
                "Authorization",
                $"AWS4-HMAC-SHA256 Credential={_options.AccessKeyId}/{scope}, SignedHeaders={signedHeaders}, Signature={signature}");
        }

        return req;
    }

    public static string ComputeCacheKey(string baseModelId, string repoCommitSha)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseModelId);
        ArgumentException.ThrowIfNullOrWhiteSpace(repoCommitSha);
        string material = string.Concat(baseModelId.Trim(), ":", repoCommitSha.Trim());
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(material)));
    }

    internal static void VerifySha256(byte[] bytes, string expectedSha, string cacheKey)
    {
        string actual = Convert.ToHexStringLower(SHA256.HashData(bytes));
        if (!string.Equals(actual, expectedSha, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"SHA-256 verification failed for cached adapter '{cacheKey}': expected {expectedSha}, got {actual}.");
        }
    }

    private static byte[] HmacSha256(byte[] key, string data)
        => HMACSHA256.HashData(key, Encoding.UTF8.GetBytes(data));

    private static void ValidateCacheKey(string cacheKey)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(cacheKey);
        if (cacheKey.Contains('/') || cacheKey.Contains('\\') || cacheKey.Contains("..", StringComparison.Ordinal))
            throw new ArgumentException($"Invalid cache key '{cacheKey}'.", nameof(cacheKey));
    }

    public void Dispose()
    {
        if (_ownsHttp) _http.Dispose();
    }
}

/// <summary>
/// Offline filesystem cache using the exact same <c>adapters/{cacheKey}/</c> layout as <see cref="GarageS3AdapterCache"/>.
/// </summary>
public sealed class LocalDiskAdapterCache : IAdapterArtifactCache
{
    private readonly string _rootDir;

    public LocalDiskAdapterCache(string rootDir)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootDir);
        _rootDir = Path.GetFullPath(rootDir);
    }

    public Task<bool> ExistsAsync(string cacheKey, CancellationToken ct = default)
    {
        string dir = GetEntryDir(cacheKey);
        bool exists = File.Exists(Path.Combine(dir, "manifest.json")) &&
                      File.Exists(Path.Combine(dir, "adapter_model.bin"));
        return Task.FromResult(exists);
    }

    public async Task<CachedAdapterArtifact?> TryGetAsync(string cacheKey, CancellationToken ct = default)
    {
        string dir = GetEntryDir(cacheKey);
        string manPath = Path.Combine(dir, "manifest.json");
        string binPath = Path.Combine(dir, "adapter_model.bin");
        if (!File.Exists(manPath) || !File.Exists(binPath)) return null;

        byte[] manBytes = await File.ReadAllBytesAsync(manPath, ct).ConfigureAwait(false);
        var manifest = JsonSerializer.Deserialize(manBytes, AdapterCacheJsonContext.Default.CachedAdapterManifest)
            ?? throw new InvalidDataException($"Corrupted local adapter manifest for '{cacheKey}'.");
        byte[] binBytes = await File.ReadAllBytesAsync(binPath, ct).ConfigureAwait(false);
        GarageS3AdapterCache.VerifySha256(binBytes, manifest.AdapterSha256, cacheKey);
        return new CachedAdapterArtifact(manifest, binBytes);
    }

    public async Task PutAsync(CachedAdapterManifest manifest, byte[] adapterBytes, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(adapterBytes);

        string dir = GetEntryDir(manifest.CacheKey);
        Directory.CreateDirectory(dir);
        manifest.AdapterSha256 = Convert.ToHexStringLower(SHA256.HashData(adapterBytes));
        manifest.ByteSize = adapterBytes.LongLength;

        await File.WriteAllBytesAsync(Path.Combine(dir, "adapter_model.bin"), adapterBytes, ct).ConfigureAwait(false);
        byte[] manBytes = JsonSerializer.SerializeToUtf8Bytes(manifest, AdapterCacheJsonContext.Default.CachedAdapterManifest);
        await File.WriteAllBytesAsync(Path.Combine(dir, "manifest.json"), manBytes, ct).ConfigureAwait(false);
    }

    private string GetEntryDir(string cacheKey)
    {
        if (string.IsNullOrWhiteSpace(cacheKey) || cacheKey.Contains('/') || cacheKey.Contains('\\') || cacheKey.Contains("..", StringComparison.Ordinal))
            throw new ArgumentException($"Invalid cache key '{cacheKey}'.", nameof(cacheKey));
        return Path.Combine(_rootDir, "adapters", cacheKey);
    }
}
